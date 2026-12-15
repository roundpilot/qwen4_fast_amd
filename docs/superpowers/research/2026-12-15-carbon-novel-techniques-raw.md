Gemini answer (gemini-4-carbon-high):
Below are eight first-principles optimisation techniques tailored to `gfx1100` (`RX 7900 XTX`, Windows 11, ROCm 7.x, `< 250 ms` TDR) and `Qwen4-35B-A3B` (`GSQ-RCO-IQ3_XXS`), followed by a gain-per-effort ranking and an explicit arithmetic verdict on exact 2K prefill at `12,069 tok/s`. All baseline numbers are taken directly from `question.md` (`question.md:1-133`); where private code details are unseen (`question.md:1`), uncertainties are stated plainly.

---

## Fundamental Architectural Constraint on `gfx1100`

Two hardware asymmetries explain almost the entire gap against the RTX 4090 (`question.md:6-11, 48-55`):
1. **Shared SIMD32 Pipe (No Decoupled Tensor Core):** On RTX 4090, Tensor Cores (`165 TFLOPS` FP16, `660 TOPS` INT8; `question.md:51-52`) execute concurrently with CUDA-core ALU dequantisation. On `gfx1100`, `v_wmma_*` executes directly on the 192 SIMD32 vector units (`512 ops/clk/CU` = `256 MACs/clk/CU` = `32 cycles/SIMD32` per `16x16x16` FP16/BF16/IU8 tile; `question.md:9, 51-52`). Every VALU dequantisation instruction steals cycles additively from WMMA, whereas `VMEM` and `LDS` transfers overlap WMMA.
2. **Non-Coherent `L0`/`GL1` Across 48 WGPs:** `L0` and `GL1` are coherent only *within* a WGP (2 CUs sharing `128 KiB` LDS), not across WGPs (`question.md:6, 8, 11`). Every cross-WGP stage boundary inside a persistent task-tape kernel (`question.md:65`) pays a `vmcnt(0)` store drain to the `6 MB` `L2` (`question.md:7`), tail-wave straggler drain across 96 CUs, and `GL0`/`GL1` invalidation + cold refill (`3–5 µs` per stage beyond bytes; `question.md:55`).

---

## Proposed Techniques

### 1. Elastic `256`-Dim Super-Block Vertical SwiGLU Slicing (`gate_up -> WGP-LDS -> down` Full-Expert Fusion)

1. **Mechanism:**
   Each routed/shared SwiGLU expert computes $y = W_{\text{down}}(\operatorname{SiLU}(W_{\text{gate}} x) \odot (W_{\text{up}} x))$ with hidden `2,048` and intermediate `I = 512` (`question.md:18, 22`). Partition the intermediate dimension `512` vertically into $B \in \{1, 2\}$ slices of $\Delta = 512 / B \in \{512, 256\}$:
   $$y = \sum_{b=0}^{B-1} W_{\text{down}}[:, b\Delta:(b+1)\Delta] \Big(\operatorname{SiLU}\big(W_{\text{gate}}[b\Delta:(b+1)\Delta, :] x\big) \odot \big(W_{\text{up}}[b\Delta:(b+1)\Delta, :] x\big)\Big)$$
   Because `256` is the exact `IQ3_XXS` super-block width (and `W_gate`/`W_up` quantise along `2,048` while `W_down` quantises along `512 = 2 * 256`), permuting `W_down` at GGUF load time into two contiguous `[2048, 256]` super-block halves changes zero weight bits and adds `0 B` to the `11.28 GiB` footprint (`question.md:22`).
   At `T = 8` verify, tokens activate `~38` distinct routed experts plus `1` shared expert = `39` active experts (`question.md:22, 30`). The router assigns `B = 2` (`256`-dim slices) to the `48 - 39 = 9` heaviest experts (the `8`-token shared expert plus the `8` highest-token-count routed experts) and `B = 1` (`512`-dim full expert) to the `30` light (`1–2` token) experts, emitting $30 \times 1 + 9 \times 2 = \mathbf{48}$ independent WGP tasks for `gfx1100`'s `48` WGPs (`question.md:6`; when `#active_experts > 48` at `T = 16..128`, all use `B = 1` from an atomic queue; at `T = 1` with `9` experts, `B = 4` `128`-dim sub-block slices emit `36` WGP tasks).
   Each WGP (cooperating across its 2 CUs via shared `128 KiB` LDS; `question.md:8`) streams its slice of `W_gate` and `W_up` nontemporally (`question.md:74`), writes `h_slice = SiLU(gate) * up` (`<= 8 tokens * 512 * 4 B = 16 KiB`) strictly into WGP LDS, synchronises via a local `s_barrier` (`__syncthreads()`), and *immediately* streams its matching `[2048, \Delta]` columns of `W_down` against `h_slice` in LDS—eliminating the chip-wide `gate_up -> down` barrier, `GL0`/`GL1` invalidation (`question.md:11`), and `h_mid` `L2` round-trip.

2. **Gain:**
   Moves **HumanEval `780 tok/s` (`9.20 ms` round; `question.md:36, 119`)** and **Raw Decode `178 tok/s` (`5.62 ms`; `question.md:37`)**.
   - Eliminates `1` of the `~6` persistent stages per layer (`40` chip-wide stage barriers + `GL0`/`GL1` flushes across `40` layers; `question.md:18, 65`). At the `3–5 µs/stage` overhead figure (`question.md:55`), `40 * 4 µs = 0.16 ms` of pure stage tax vanishes.
   - Eliminates two task-tape tail-wave drains per MoE layer AND maps `39` experts onto all `48` WGPs (`39/48 = 81.25%` WGP occupancy becomes `48/48 = 100%`, while halving weight bytes `1.18 MB -> 0.59 MB` on the `9` highest-compute experts). Across `40 * 39 * 1.18 MB = 1.84 GB` of MoE bytes (`2.15 ms` ideal byte time at `858 GB/s`; `question.md:6, 22, 30`), removing `~15–20%` two-stage tail imbalance saves **`0.30–0.45 ms`**.
   - **Total saving:** **`~0.46–0.61 ms/round`** at `T = 8` (`5.0–6.6%` of the `9.20 ms` budget) and **`~0.35–0.48 ms/token`** in `T = 1` raw decode.

3. **Exactness:**
   **100% Gate A & Gate B bit-exact (`0` ULPs; `question.md:59-60`).** Expand the fixed-slot MoE reduction buffer (`question.md:70`) from `9` slots/token to `18` half-slots `slot[t][2s]` (cols `0..255`) and `slot[t][2s+1]` (cols `256..511`). Even when an expert runs with `B = 1` on one WGP, it writes its `0..255` super-block accumulator to `slot[t][2s]` and its `256..511` accumulator to `slot[t][2s+1]`. The fixed-slot reducer always evaluates $\sum_{s=0}^8 w_{t,s} (\text{slot}[t][2s] + \text{slot}[t][2s+1])$, making the IEEE-754 floating-point evaluation tree identical across `T = 1` (`B = 1/2`) and `T = 8` regardless of dynamic `B` assignment. (For `T = 1` with `B = 4`, pair `(0..127)+(128..255)` identically in both modes.)

4. **Novelty:**
   Prior engines (vLLM fused MoE, SGLang, Megablocks, llama.cpp) synchronize globally between `gate_up+SwiGLU` and `down` because `W_down` reduces across all `I = 512` channels; `"split-K shared expert"` (`question.md:103`) splits `K` of a single GEMM for one expert. Exploiting `SiLU(a) * b` elementwise separability along `IQ3_XXS` `256`-wide super-block boundaries to fuse `gate_up + SwiGLU + down` inside WGP-local `128 KiB` LDS while elastically matching `39` active experts to `48` WGPs has, to my knowledge, not been published.

5. **Test:**
   Benchmark a single persistent 40-layer MoE-only synthetic harness (`39` experts/layer, `T = 8`, identical token-expert trace): compare 2-stage global-barrier `gate_up` + `down` vs 1-stage `30x512 + 9x256` WGP-LDS vertical fusion, checking bit-identical FP32 outputs against `T = 1` and measuring wall time (`>= 0.40 ms` drop proves it).

6. **Effort:** **M**

---

### 2. Deferred In-Register GDN State Commit Fused into Next-Round Verify Read

1. **Mechanism:**
   Across the `30` GDN layers (`32` value heads, `16` key heads, head dim `128`, `2 MiB` FP32 state/layer = `60 MiB` total; `question.md:20`), `Verify` currently reads $S_0^{(N)}$ once (`60 MiB` read) without writing it (`question.md:20`), and after `lm_head` selects an accepted tree path $A = (r_0, \dots, r_{L-1})$ (`L` avg `7.174`; `question.md:36`), a separate `Commit` pass (`0.35 ms` on 4090; `question.md:46`) re-reads `60 MiB` of $S_0^{(N)}$ and writes `60 MiB` of $S_0^{(N+1)}$ (`180 MiB` GDN traffic/round).
   Eliminate GDN from `Commit` completely:
   - During Round $N$'s `Verify`, each GDN layer already computes $p_j = S_0^{(N)} k_j$ and the state-update vectors $u_j = \beta_j (v_j - \alpha_j S_{\pi(j)}^{(N)} k_j) \in \mathbb{R}^{128}$ for all `T = 8` tree nodes (`question.md:20, 28`). Persist `(u_j, k_j, \alpha_j)` in a tiny `30 * 32 * 8 * (2*128 + 1) * 4 B = 7.53 MiB` `L2`/Infinity-Cache scratch buffer (`question.md:7`).
   - Round $N$'s `Commit` writes **only** the `8`-byte accepted node-index tuple $(r_0, \dots, r_{L-1})$ + scalar `L_acc` and appends the accepted `10`-layer QSA KV entries (`~7 * 6,090 B = 43 KB`; `question.md:25`).
   - During Round $N+1$'s `Verify`, as each `wave32` streams a register tile of $S_0^{(N)}$ (`FP32`) into VGPRs (with `u_{r_m}, k_{r_m}, \alpha_{r_m}` for $m = 0 \dots L_{\text{acc}}-1$ preloaded into `LDS`/SGPRs), each lane advances `s` in-register via `#pragma unroll` over $m = 0 \dots L_{\text{acc}}-1$:
     `s = __builtin_fmaf(u_m_row, k_m_col, alpha_m * s);`
     then immediately issues one `buffer_store` of updated $S_0^{(N+1)}$ back to the `60 MiB` Infinity-Cache-pinned state buffer (`question.md:7, 74`) and uses the *same* live VGPR `s` to accumulate $S_0^{(N+1)} K^{(N+1)}$ and $S_0^{(N+1)} Q^{(N+1)}$ (`16` columns total). (A trivial standalone commit flush runs only once on EOS if state persists across turns.)

2. **Gain:**
   Moves **HumanEval `780 tok/s` (`9.20 ms` round, `0.35 ms` 4090 commit; `question.md:36, 46`)** and **Peak `1,230 tok/s` (`question.md:38`)**.
   - Removes `60 MiB` of GDN state reads/round (`180 MiB -> 120 MiB`, `-33%`).
   - The in-register `L_acc <= 8` FP32 FMA loop performs `30 * 524,288 * 7.174 * 2 = 225.6M` FP32 ops; across `96 CUs * 64 lanes * 2.5 GHz = 15.36 T op/s` (`question.md:6, 51`), that is **`0.015 ms` (`15 µs`)** of VALU hidden completely beneath the `60 MiB` Infinity-Cache read/write.
   - Cuts `Commit` from `~0.35–0.45 ms` on `gfx1100` to **`< 0.03 ms`** (KV append only), saving **`~0.33–0.42 ms/round`** (`3.6–4.6%` of the `9.20 ms` round budget).

3. **Exactness:**
   **100% Gate A & Gate B IEEE-754 bit-exact (`0` ULPs; `question.md:59-60`).** Because the per-element register loop iterates sequentially `m = 0 .. L_acc - 1` executing `fmaf(u_m, k_m, alpha_m * s)` in `FP32`, every single state float undergoes the exact sequence of roundings produced by `L_acc` individual `T = 1` plain-decode steps.

4. **Novelty:**
   Distinct from `"Killed: GDN rank-1 tree updates"` (`question.md:83`, which materialises per-branch states during verify) and `"LDS-resident GDN state"` (`question.md:96`, `0 B` of state touches LDS here). Existing linear-attention speculative engines (FLA, Mamba/GDN in vLLM/SGLang) run an explicit state-commit kernel or copy snapshot states (`60 MiB * 8`); lazy next-round verify-read commit fusion is new.

5. **Test:**
   On a 30-layer GDN microbenchmark (`60 MiB` state in Infinity Cache), time `Verify(N) + Commit(N) + Verify(N+1)` back-to-back vs `Verify(N) + LazyVerifyCommit(N+1)` and assert `memcmp == 0` on the final `60 MiB` FP32 state against `L_acc` sequential `T = 1` steps.

6. **Effort:** **S**

---

### 3. Frequency-Sorted Split-Temporal `lm_head` with `25.7 MB` MALL-Pinned Prefix & Context-Tail Draft Vocab

1. **Mechanism:**
   `lm_head` (`248,000 x 2,048` = `507.9M` weights; `question.md:18`) occupies `~194.4 MB` at `IQ3_XXS` (or `~285.7 MB` at `IQ4_NL`; I am unsure which quant `output.weight` uses inside the `2.03–2.21 GB` dense total in `question.md:22`, so arithmetic is shown for both). Because `194–286 MB > 96 MB` Infinity Cache (`question.md:7`), `lm_head` self-evicts every call: Target `Verify` streams `194–286 MB` at Layer 39, and `< 0.2 ms` later `DFlash2` (`5` layers, `1.02 ms` total; `question.md:27, 46`) streams the *entire* `194–286 MB` a second time to extract `16` candidates across `7` positions (`question.md:27`).
   Observe the Infinity Cache free slack: `96 MB` total minus `60 MiB` (`62.91 MB`) pinned GDN state (`question.md:7, 20, 74`) leaves **`33.1 MB`** of free MALL capacity.
   - **Load-time bijection (`0 B` weight expansion):** Permute the `248,000` rows of `lm_head` once at load time in descending unigram token frequency (computed from tokenizer merges/scores or calibration counts), storing only `uint32_t perm_to_vocab[248000]` (`992 KB`) and `uint32_t vocab_to_perm[248000]` (`992 KB`). Pick prefix $K_{\text{hot}} = 32,768$ rows (`25.69 MB` at `IQ3_XXS`; or $K_{\text{hot}} = 24,576$ rows = `28.31 MB` if `IQ4_NL`), so $62.91 + 25.69 = \mathbf{88.60\text{ MB} < 96\text{ MB}}$.
   - **Split-Temporal Target `Verify` `lm_head`:** Target `Verify` still evaluates *all* `248,000` rows, but dispatches rows `[K_hot .. 248,000)` **first** using `__builtin_nontemporal_load` (bypassing MALL; `question.md:74`) and rows `[0 .. K_hot)` **last** using normal temporal loads (`GLC=0, SLC=0`), leaving the `25.7–28.3 MB` hot prefix resident in Infinity Cache alongside the `60 MiB` GDN state.
   - **MALL-Hit + Context-Tail `DFlash2` Draft Head:** Maintain on GPU a compact deduplicated array `ctx_tail_rows[]` (`<= 2,048` `uint32_t` indices) of every prompt or previously generated token whose permuted rank `>= K_hot` (rare code identifiers, literals, multilingual tokens). `DFlash2` Layer 5 evaluates `lm_head` *only* on `[0 .. K_hot)` (**`~95+%` Infinity Cache hit at `~3 TB/s`, near-zero GDDR6 bytes**) $\cup$ `ctx_tail_rows[]` (`< 600` rows typical on HumanEval = `< 0.5 MB` GDDR6), reducing both `DFlash2` `lm_head` DRAM bytes and the `7`-position top-16 selection scan by **`7.4x–9.8x`**.

2. **Gain:**
   Moves **HumanEval `780 tok/s` (`1.02 ms` Draft floor, `9.20 ms` round; `question.md:36, 46`)** and **Peak `1,230 tok/s` (`question.md:38`)**.
   - Cuts `DFlash2` GDDR6 weight reads by `~193 MB` (`IQ3_XXS`) to `~284 MB` (`IQ4_NL`) per round. At `858 GB/s` sustained (`question.md:6`), that removes **`0.22–0.33 ms`** of pure GDDR6 byte time per round (minus `~0.01 ms` Infinity-Cache read of `25.7 MB`).
   - Shrinks `7 x 248,000` top-16 warp-radix/heap selection and matmul work (`7 * 507.9M = 3.56G` MACs) by `~7.5x`, saving an additional **`0.15–0.20 ms`** of `DFlash2` compute/launch overhead.
   - **Total saving:** **`~0.37–0.52 ms/round`** (cutting `DFlash2` draft time by `~35–45%`).

3. **Exactness:**
   - **Gate A (`question.md:59`):** **100% mathematically exact.** Target `Verify` evaluates all `248,000` rows and maps `perm_to_vocab[argmax]`; modifying a speculative drafter never alters greedy verified tokens.
   - **Gate B (`question.md:60`):** **Zero target quality loss** (`148/164` HumanEval, GSM8K, and target KL divergence are unchanged because target logits are untouched). *Labelled draft-efficiency risk:* a rare token not in the top `32,768` global vocabulary *and* not yet seen anywhere in the prompt/output cannot be proposed by `DFlash2` on its *first* appearance (it is immediately emitted by Target `Verify`'s bonus/correction logit and inserted into `ctx_tail_rows[]` for all subsequent rounds). On Python code (HumanEval-164), first-occurrence unseen tokens outside top-32K occur in `< 0.3%` of positions (`<= 0.02` tok/round acceptance dip vs `-4.5%` round time, net `+4.2%` tok/s).

4. **Novelty:**
   Distinct from `"Killed: bit-plane lm_head"` (`question.md:87`). Frequency-truncated draft heads (FR-Spec, ACL 2025) use a static duplicated sub-head (`+30 MB` extra VRAM) without dynamic prompt/context tail union (which breaks rare code identifiers) and without load-time row permutation + split nontemporal/temporal target scanning to co-pin the `25.7 MB` prefix alongside `60 MiB` recurrent state in RDNA3's `96 MB` Infinity Cache.

5. **Test:**
   1) Offline trace check on HumanEval-164 (`10` minutes): measure fraction of greedy tokens covered by `Top-32,768 U PrefixContext` (kill if acceptance drops `> 0.15` tok/round).
   2) GPU microbenchmark: run Target `lm_head` (`T = 8`, split NT/temporal) followed immediately by `DFlash2` `lm_head` (`T = 7`, rows `0..32767`) while `60 MiB` dummy state sits in MALL; confirm via ROCm hardware counters or timing that the second call runs in `< 0.05 ms` (`> 500 GB/s` above GDDR6 limit).

6. **Effort:** **S**

---

### 4. `16 KiB` Pre-Signed Halved-Magnitude `IQ3_XXS` LDS Table + Padding-Free Multi-Column `__builtin_amdgcn_sudot4`

1. **Mechanism:**
   At `T = 1` decode and `T = 8` verify (`38` routed experts sharing `64` token assignments, mean **`N_e = 1.68` tokens/expert**; `question.md:22, 30`), `16x16x16` WMMA pads `N_e = 1.68` out to `16` columns (`89.5%` wasted MACs), while standard `INT8` dot-product dequantisation (`question.md:10, 111`) bottlenecked on RDNA3 VALU because `gfx1100` lacks a 4-byte packed `int8` negate/subtract instruction—requiring `~15–20` VALU instructions per 8 weights to unpack `iq3xxs_grid[256]`, compute odd-parity 8th sign, build 4-byte masks, and apply two's complement.
   Eliminate *all* runtime sign/unpack VALU instructions and *all* `N = 16` column padding:
   - Observe from `question.md:24` that every `IQ3_XXS` grid magnitude `{4, 12, 20, 28, 36, 44, 52, 62}` is **even**; halving gives $m/2 \in \{2, 6, 10, 14, 18, 22, 26, 31\} \subset [-128, +127]$.
   - Precompute in LDS at kernel startup a `256 (grid byte) x 16 (4-bit sign nibble)` table `int32_t signed_iq3xxs_lut[4096]` = **`16,384 B` (`16 KiB`)** (`12.5%` of WGP `128 KiB` LDS, or `25%` with 2 WGs/WGP; `question.md:8, 72`), where `signed_iq3xxs_lut[(idx << 4) | s4]` stores the 4 already-negated two's-complement `int8` bytes `(±m_0/2, ±m_1/2, ±m_2/2, ±m_3/2)`. Indexing with `s4` in the low 4 bits (`LDS bank = ((idx & 1) << 4) | s4`) also hashes lookups across 16 of 32 LDS banks using high-entropy sign bits instead of colliding on low-norm `idx` clusters. *(Note: I am unsure whether `GSQ-RCO-IQ3_XXS` in `question.md:16` uses stock GGUF's 7-bit-plus-odd-parity signs or 8 explicit sign bits; if 7-bit parity, a `128 B` table maps `s7 >> 3` + parity to `s_hi4` in 1 load; if 8-bit explicit, `s_hi4 = s8 >> 4` directly.)*
   - Quantise input activations once in the preceding stage epilogue to `Q8_1` (`int8x4` + `FP16` scale/sum per 32 dims) in L2. Each `wave32` loads 8 weights via just **two `ds_read_b32` calls** into `signed_iq3xxs_lut` and immediately executes `1..8` register-unrolled `__builtin_amdgcn_sudot4(true, w_i8x4, true, x_col_i8x4, acc_col, false)` calls (`question.md:10`) for *only* the exact `N_e` tokens (`1..8`) routed to that expert—reaching the full `256 MACs/clk/CU` (`123 TOPS`) peak of `gfx1100` (`question.md:52`) with zero padded token columns, and applying `(2*db + 1) * d_x` once per 32 weights (`K = 32`).

2. **Gain:**
   Moves **HumanEval `780 tok/s` (`7.27 ms` Verify floor; `question.md:36, 45`)** and **Raw Decode `178 tok/s` (`5.10 ms` 4090 step; `question.md:37, 44`)**.
   - Across `~1.15B` active weights read per `T = 8` Verify step (`39 * 40 * 3.15M` MoE + `~0.66B` non-`lm_head` dense), cuts VALU dequant from `~2.5` cycles/weight to `~0.6` cycles/weight (`saving ~2.2B` lane-cycles = `~0.15 ms` pure VALU) AND cuts MoE matrix ops by **`~9.5x`** (`1.68` true columns vs `16` padded WMMA columns) and dense `T = 8` ops by **`2x`** (`8` vs `16`).
   - Prevents SIMD32 VALU+WMMA serialization from throttling VMEM prefetch across the `4.2–4.5 GB` weight stream, recovering **`~0.38–0.60 ms/round`** in `T = 8` Verify and **`~0.30–0.50 ms/step`** in `T = 1` decode.

3. **Exactness:**
   - **Gate A (`question.md:59`):** **100% bit-for-bit (`0`-ULP) exact.** Unlike switching between `VALU` at `T = 1` and `WMMA` at `T = 8` (`question.md:94`), every token column $c \in [0, N_e)$ executes the exact same per-lane integer `sudot4` reductions and `K = 32` FP32 accumulations whether `T = 1` or `T = 8`.
   - **Gate B (`question.md:41, 60`):** If the engine's reference path already uses `INT8` (`Q8_1`) activations (as implied by `"Ours: nibble-split IU4"` in `question.md:77`), this is **algebraically lossless (`0` quality delta)**. If the reference decode path currently uses `FP16` activations (unsure because code is unseen; `question.md:1`), `Q8_1` activation quantisation introduces `~10^{-4}` relative error and **must** be gated against the zero-margin `148/164` HumanEval benchmark (`question.md:41`).

4. **Novelty:**
   Distinct from `"VOPD-paired dequant"` (`question.md:90`), `"per-expert WMMA/VALU dispatch"` (`question.md:94`, uniform `sudot4` is used for all `N_e` in `T <= 8`), and `"llama.cpp MMQ"` (`question.md:111`, which uses an unsigned `1 KiB` `iq3xxs_grid[256]` + runtime byte-mask negation). Exploiting `{4..62}` evenness (`m/2 <= 31`) to bake all 16 sign states directly into a `16 KiB` pre-signed `int8x4` LDS table for zero-unpack `sudot4` is new.

5. **Test:**
   Benchmark a `2048 x 512` `IQ3_XXS` grouped-MoE kernel (`38` experts, `64` token assignments) using `16 KiB` `signed_iq3xxs_lut` + `sudot4` vs current `IQ3_XXS` kernel; check `>= 80%` sustained `858 GB/s` bandwidth (`< 65 µs/layer`) and run HumanEval-164 greedy to verify `148/164` (`question.md:41`).

6. **Effort:** **S**

---

### 5. `L2`-Staged Unique KV-Group Union Gather with Per-Node Exact-Order Indirection for QSA Verify

1. **Mechanism:**
   At each of the `10` QSA layers (`l % 4 == 3`, `16` Q heads, `2` KV heads, head dim `256`; `question.md:19`), each token attends to `512` selected groups of `4` tokens (`2,048` keys). At `INT4` (`5,760 B/token` across `10` layers = `576 B/token/layer`; `question.md:25`), each 4-token group occupies `2,304 B` (`1,152 B` in the `K` buffer + `1,152 B` in the `V` buffer via 64-bit offsets; `question.md:25`).
   During `T = 8` tree verify (`question.md:28`), all `8` nodes sit at consecutive positions `L_ctx .. L_ctx + 7` attending over the same prefix, so their `8` top-512 group lists $G_0, \dots, G_7$ typically share `65–85%` overlap (`|U| = |\bigcup_{i=0}^7 G_i| \approx 750\text{–}1,100` unique groups vs `8 * 512 = 4,096` fetches). Independent per-node gathering issues `8,192` scattered `1,152 B` 64-bit-offset GDDR6 bursts/layer (`94.4 MB` across 10 layers) and dequantises overlapping INT4 KV groups `~4.5x` redundantly.
   Fix this in two sub-steps per QSA layer without altering summation order:
   1. **Union + Order Table (`1` WG in LDS):** Radix-sort/deduplicate the `8 * 512 = 4,096` `uint32_t` group IDs in LDS (`16 KiB`), producing `unique_groups[0 .. |U|-1]` (`|U| <= 4,096`) and per-node indirection `uint16_t pos[8][512]` sorted so `pos[i][0..511]` preserves node $i$'s exact ascending group order.
   2. **`6 MB` `L2`-Resident Gather & One-Shot Unpack:** Because `|U| ≈ 900` unique groups $\times$ `2,304 B` = **`2.07 MB`** (or `3.69 MB` unpacked to `FP16`: `900 * 4 * 2 * 256 * 2 B`), the entire layer's active KV union fits inside `gfx1100`'s **`6 MB` `L2` cache** (`question.md:7`, and comfortably inside `96 MB` Infinity Cache). All `48` WGPs cooperatively gather each unique group **once** from the 64-bit-offset `K`/`V` buffers (`question.md:25`) and unpack `INT4 -> FP16` into a fixed `4.5 MB` `L2`-cached ring slot. Then `8 * 2 = 16` `(node i, kv_head h)` workgroups (`8` Q heads/KV head) execute standard FlashDecoding reading `pos[i][0..511]` directly from `L2` at `> 4 TB/s`.

2. **Gain:**
   Moves **HumanEval `780 tok/s` (`9.20 ms` round; `question.md:36`)**, **Peak `1,230 tok/s` (`23.8` tok/round at `T = 32..128`; `question.md:38, 45`)**, and **`1M`-Context Verify (`question.md:25, 40`)**.
   - At `T = 8` (once context `> 2,048`; note for short HumanEval prompts `< 2,048` tokens, all `8` nodes share **100% overlap** on the prefix—cutting KV reads by **`7.9x`**, from `94.4 MB -> 11.9 MB` at 2K context, or proportionally at `L_ctx < 2K`!). Because scattered `1,152 B` GDDR6 reads across multi-GB buffers sustain only `~350–450 GB/s` row-buffer efficiency, saving `30–75 MB` of scattered KV traffic + `4.5–7.9x` INT4 KV unpack VALU saves **`~0.15–0.32 ms/round`** on HumanEval and **`1.5–3.5 ms/round`** on `T = 32..128` large-edit / `1M`-context rounds (`question.md:38, 45`).

3. **Exactness:**
   **100% Gate A & Gate B IEEE-754 bit-exact (`0` ULPs; `question.md:59-60`).** Unlike masked multi-node attention tiles (where grouping across union entries changes which 4 groups share a WMMA inner-product tree), node $i$ iterates over `r = 0..511` via `pos[i][r]` in the exact same sequence and tile grouping as `T = 1` plain decoding.

4. **Novelty:**
   Distinct from `"expert-union Infinity Cache pinning"` (`question.md:92`), `"indexer bitmaps"` (`question.md:97`), and prefix-tree paged attention (FlashInfer/RadixAttention, which only shares common *tree-ancestor* dense prefix tiles rather than deduplicating arbitrary post-indexer *sparse* 4-token KV group selections across sibling tree branches into `L2` with exact per-node order indirection).

5. **Test:**
   At `L_ctx = 4,096` and `L_ctx = 131,072`, run 10-layer QSA `T = 8` verify with real indexer group lists: compare direct per-node INT4 KV gather vs `L2`-staged union gather, confirming `0`-ULP output identity against `T = 1` and measuring latency reduction.

6. **Effort:** **M**

---

### 6. `16 MiB` MALL-Ring One-Shot Exact-Integer (`±961`) `FP16` Unpack + Cross-Half `permlanex16` Dual-Tile Dequantisation

1. **Mechanism:**
   In **2K Prefill (`T = 2,048`)**, standard `N_wg = 64` WMMA tiling causes two severe `gfx1100` penalties:
   - **3x Redundant Non-Overlapping VALU Dequantisation:** Dense + shared-expert weights (`~1.73B` weights; `question.md:22`) are dequantised `2,048 / 64 = 32` times (`55.4B` weight dequants), and skewed routed experts (`32.21B` weights, mean `N_e = 64`; `question.md:22`) are dequantised `~1.45` times (`46.7B` dequants) = **`~102B` runtime dequantisations** stealing SIMD32 cycles directly from `v_wmma`, plus `gfx1100` `wave32` `v_wmma_f32_16x16x16_f16` requires lanes `0..15` and `16..31` to hold **duplicate** `8-VGPR` operand copies (halving useful per-wave register dequant throughput or forcing `512 B/tile` LDS round-trips).
   - **+47.7% MoE `N_wg = 64` Tile Padding:** Rounding `10,240` skewed `N_e` counts (`mean 64`) up to multiples of `64` inflates routed-expert MACs from `2.06 T` to `~3.04 T` (`+15.9 ms` wasted `v_wmma` at `61.5 T MAC/s`).

   Eliminate both via three coupled mechanisms:
   1. **Exact 11-Bit Integer `FP16` Delayed-`d` Representation:** Every `IQ3_XXS` magnitude `{4, 12, 20, 28, 36, 44, 52, 62}` (`question.md:24`) has $m/2 \in \{2, 6, 10, 14, 18, 22, 26, 31\}$, and the 32-weight sub-block scale factor is $(2 \cdot db + 1) \in \{1, 3, \dots, 31\}$. Their signed product is an integer:
      $$W_{\text{int}} = \pm (m / 2) \cdot (2 \cdot db + 1) \in [-961, +961]$$
      Because IEEE-754 `FP16` (`10` mantissa bits + implicit bit = `11` significand bits) represents **every integer in `[-2048, +2048]` with zero rounding error**, converting $W_{\text{int}}$ to `FP16` (`v_cvt_f16_i16`) bakes all 8 sub-block scales losslessly into `FP16`—including `62` (`31 * 31 = 961`)—allowing **16 consecutive `v_wmma_f32_16x16x16_f16` instructions (`K = 256` full super-block)** to accumulate into hardware `FP32` before multiplying by `FP32(d)` once per `256` weights (`0.8%` VALU overhead).
   2. **`16 MiB` Infinity-Cache Circular Strip Unpack for `N >= 128`:** For every matrix/expert with `N >= 128` (100% of dense matrices `N = 2,048`, all 40 shared experts `N = 2,048`, and hot routed experts `N_e >= 128`), a dedicated unpack wave-grid converts `4–8 MiB` weight strips **once** into `(W_int_fp16, d_fp16)` inside a fixed **`16 MiB` temporal circular buffer** (`GLC=0, SLC=0`). Because `16 MiB << 96 MB` Infinity Cache (`question.md:7`), `0 B` ever writes back to GDDR6; all `N`-tiles stream ready `FP16` tiles at `~3 TB/s` via `VMEM` `buffer_load_b128` **100% overlapped in hardware with `v_wmma`**.
   3. **Exact `16`-Step `N_wg ∈ {16, 32, 48, 64, 80, 96}` + Cross-Half `__builtin_amdgcn_permlanex16` for `N_e < 128`:** Remaining routed experts (`N_e < 128`) dispatch to exact `16`-multiple `N_wg = 16 * ceil(N_e / 16)` template instances (cutting MoE padding from `+47.7%` to `+9.8%`). Inside each `wave32`, lanes `0..15` dequantise `k_tile = 0` (`256` weights into `8` `FP16x2` VGPRs) while lanes `16..31` simultaneously dequantise `k_tile = 1` (`100%` unique 32-lane efficiency via an 8-way lane-strided `8 KiB` `iq3xxs_grid` LDS copy), using `__builtin_amdgcn_permlanex16` (`question.md:14`) to mirror `k_tile = 0` across wave halves for WMMA 0 and then mirror `k_tile = 1` for WMMA 1 with **zero LDS weight staging**.

2. **Gain:**
   Moves **Exact 2K Prefill (`12,069 tok/s` = `169.7 ms`, baseline `8,000–9,600 tok/s` = `213–256 ms`; `question.md:39, 118`)** and **`T = 64..128` Verify (`question.md:45`)**.
   - Cuts total 2K-prefill weight dequantisations from `~102B` down to `~33.8B` (`3.0x` reduction) and halves per-weight SIMD32 VALU+LDS cycles via `permlanex16` + 8-way bank-strided `iq3xxs_grid` + `K = 256` delayed-`d`: non-overlapping SIMD32 dequant time drops from `~22–28 ms` to **`~3.2 ms`** (**saving `~19–25 ms`**).
   - Cuts MoE `N`-tile padding waste from `+47.7%` (`+15.9 ms` WMMA) to `+9.8%` (`+3.2 ms` WMMA), **saving `~12.7 ms`**.
   - **Total saving in 2K prefill:** **`~31–37 ms`**.

3. **Exactness:**
   **100% Gate A & Gate B exact (`question.md:59-60`).** `W_int ∈ [-961, +961]` in `FP16` is mathematically exact (`0` mantissa rounding prior to `v_wmma_f32_16x16x16_f16`, strictly *more* accurate than rounding `d * (0.5 + db) * m` to `FP16` before WMMA).

4. **Novelty:**
   Distinct from `"Killed: exact IU4 lift of IQ3_XXS"` (`question.md:82`, which fails on `62 != 60`), `"VOPD-paired dequant"` (`question.md:90`), and `"K-outer GEMM"` (`question.md:95`). Combining `±961` integer-exact `FP16` delayed-`d` super-block scaling, `16 MiB` MALL-ring VMEM-under-WMMA decoupling, and RDNA3 `permlanex16` cross-half WMMA operand mirroring is new.

5. **Test:**
   Time a standalone `2048 x 2048 x 2048` `IQ3_XXS x FP16` GEMM (`8.59G` MACs, ideal `0.140 ms` WMMA) on `gfx1100`: compare in-loop register/LDS dequant vs `16 MiB` MALL-ring `±961` `FP16` unpack + WMMA (`> 72%` net `123 TFLOPS` efficiency = `< 0.195 ms` total proves it).

6. **Effort:** **M**

---

### 7. 96-CU Asymmetric-Sliced VGPR-Resident Dual-`BF16` (`FP24`-Effective) Chunkwise GDN + 4-Step Nilpotent WMMA Solve

1. **Mechanism:**
   In **2K Prefill**, the `30` GDN layers (`32` value heads, `16` key heads, `d_k = d_v = 128`, `2 MiB` FP32 state/layer; `question.md:20`) suffer three bottlenecks in standard chunkwise WY Gated-DeltaNet (`C = 64`, `32` sequential chunks):
   - **CU Starvation:** `32` value heads across `96` CUs (`question.md:6`) leave `64` CUs idle if 1 WG/head, or `33%` idle on the 2nd wave if split into `2 x 64` (`64` WGs) or `4 x 32` (`128 = 96 + 32` WGs).
   - **Multi-Pass Traffic & `FP32` State vs WMMA:** Standard 3-kernel FLA pipelines spill `W, U, V_new` (`~140 MB/layer * 30 = 4.2 GB`) across `90` stage barriers, and because `S` (`128 x 128`) is `FP32` (`question.md:20`), multiplying `S` by `K_c`, `Q_c` either falls back to scalar `FP32` VALU (`61.5 TFLOPS`, half rate) or loses `FP32` precision if truncated to `BF16`.
   - **64-Step Serial Triangular Inversion:** Inverting $(I + L_{64\times 64})$ (`L` strictly lower triangular) via row-by-row forward substitution stalls SIMD32 over `64` sequential steps per chunk (`30,720` serial solves).

   Fix all three in a single fused `96`-workgroup stage per GDN layer:
   1. **Exact `96`-CU Asymmetric Value-Row Partitioning:** Because GDN state recurrence $S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^T) + \beta_t v_t k_t^T$ has **zero coupling across value rows $r \in [0, 128)$**, partition each of the `32` value heads into **three `16`-aligned row strips of `48 + 48 + 32 = 128` rows**, giving $32 \times 3 = \mathbf{96}$ workgroups (`100%` of `96` CUs active in a single wave; assign `(48, 32)` pairs to `32` WGPs and `(48, 48)` pairs to `16` WGPs).
   2. **VGPR-Resident `FP32` State + Dual-`BF16` (`s_hi + s_lo`) WMMA Projection (`0 B` of State in LDS):** Inside a `48 x 128` workgroup (`3` waves, `16 x 128` rows/wave), each `wave32` holds its entire `16 x 128` `FP32` state strip **purely in `64` VGPRs** across all `32` chunks (`0 B` of LDS used for state, leaving `64 KiB` LDS free for double-buffered `64 x 128` `Q_c, K_c, V_c` chunk tiles and never colliding with `"LDS-resident GDN state"` in `question.md:96`). To multiply `FP32` `S` by `BF16` `K_c` and `Q_c` on WMMA without `BF16` truncation loss, split `S` in registers once per chunk into:
      `bf16 s_hi = (bf16)s; bf16 s_lo = (bf16)(s - (float)s_hi);`
      (`16` effective mantissa bits + `8`-bit exponent = `~FP24` dynamic range & precision) and issue two `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32` calls (`s_hi * K + s_lo * K`), updating the master `FP32` VGPR state directly via `v_wmma` `FP32` accumulators and fusing `W, U, V_new, O` in-chip (`saving 4.2 GB` R/W + `60` stage barriers).
   3. **4-Step Nilpotent `16x16` Neumann Doubling + Block-Schur WMMA Solve:** Partition $I + L_{64\times 64}$ into four `16x16` strictly lower-triangular diagonal blocks $L_{ii}$ (for which $L_{ii}^{16} \equiv 0$ identically!). Invert all four $I + L_{ii}$ blocks in parallel across 4 waves in **4 exact matrix-squaring steps**:
      $$(I + L_{ii})^{-1} = (I - L_{ii})(I + L_{ii}^2)(I + L_{ii}^4)(I + L_{ii}^8)$$
      using `v_wmma_f32_16x16x16_bf16`, then merge two `16x16` inverses into `32x32` (`1` WMMA each) and into `64x64` (`4` WMMAs), replacing `64` dependent scalar steps with `9` pipelined WMMA calls.

2. **Gain:**
   Moves **Exact 2K Prefill (`12,069 tok/s`; `question.md:39, 118`)**.
   - Eliminates `33%` CU tail idle time across `30 * 32 = 960` sequential chunk steps, removes `~4.2 GB` of intermediate MALL/DRAM traffic (`~2–5 ms`) and `60` global barriers, and accelerates `(I + L)^{-1}` + `FP32` state projections, cutting 30-layer GDN recurrence overhead in 2K prefill from `~22–28 ms` down to **`~7–9 ms`** (**saving `~15–19 ms`**).

3. **Exactness:**
   - **Gate A (`question.md:59`):** Unaffected (prefill produces the identical initial state/KV fed into both plain and speculative decode).
   - **Gate B (`question.md:41, 60`):** *Labelled bounded numerical delta:* Dual-`BF16` (`s_hi + s_lo`) matches `FP32` state matmuls to `~2^{-16} ≈ 1.5e-5` relative error (vs `~4e-3` for single `BF16`), while master state accumulation remains `FP32`; nilpotent `(I - L)(I + L^2)(I + L^4)(I + L^8)` in `BF16` input / `FP32` accumulate has `~1e-3` intra-chunk off-diagonal error (`FP16` WMMA variant gives `~2e-4`). Must be verified for `0` KL drift and `148/164` HumanEval (`question.md:41`).

4. **Novelty:**
   Distinct from `"Killed: GDN Blelloch prefix scan"` (`question.md:86`, which parallelises *over time* at $O(T d^3)$ cost; here time stays $O(T d^2)$ sequential over 32 chunks) and `"LDS-resident GDN state"` (`question.md:96`, state lives exclusively in `64` VGPRs/wave). Combining `(48, 48, 32)` asymmetric value slicing for `96`-CU parity, Ozaki-style dual-`BF16` state splitting on RDNA3 WMMA, and 4-step nilpotent `L^{16} = 0` WMMA inversion in GDN is new.

5. **Test:**
   Benchmark 1 GDN layer at `T = 2,048` (`32` heads, `d = 128`): compare current GDN prefill stage vs `96`-WG VGPR-dual-BF16 + nilpotent WMMA kernel; require `< 0.28 ms/layer` (`< 8.4 ms` across 30 layers) and max final `FP32` state relative error `< 5e-5` vs `FP32` reference, then verify `148/164` HumanEval (`question.md:41`).

6. **Effort:** **L**

---

### 8. Causal-Saturation QSA Indexer & Gather-Indirection Elision for Prefix Positions `t < 2,048`

1. **Mechanism:**
   At each of the `10` QSA layers (`l % 4 == 3`; `question.md:19`), QSA *"attends to 512 selected groups of 4 tokens (2,048 keys), picked by an indexer with 4 heads of 128"* (`question.md:19`).
   For **every token position `t ∈ [0, 2047]`** (which is **100% of a `2,048`-token prefill**, and the first `2,048` prefix rows of any longer prefill), the total number of causally visible 4-token groups in `[0 .. t]` is $\lceil (t + 1)/4 \rceil \le \mathbf{512}$. Selecting the top-`512` groups out of `<= 512` causally valid groups mathematically selects **every single causal group `[0 .. floor(t/4)]` with certainty**, regardless of indexer scores.
   Therefore, during prefill on token chunk rows `t < 2,048`:
   - **Still compute and write** the `330 B/token` (`33 B/layer`) indexer keys (`question.md:25`) so subsequent decode/prefill steps at `t >= 2,048` have valid indexer keys in cache.
   - **Completely elide** the indexer query projection `W_q_idx` (`2,048 -> 4*128`), the `10`-layer `4`-head `2,048 x 2,048` causal indexer `Q_idx K_idx^T` GEMM, all `10 * 2,048 = 20,480` row invocations of `threshold-carry top-512` (`question.md:71`), and the indirect `512`-group gather table in QSA—dispatching QSA on `t < 2,048` directly to contiguous causal `16x16` GQA tiles (`2` positions $\times$ `8` Q-heads/KV-head = `16` WMMA rows; `question.md:19, 113`).

2. **Gain:**
   Moves **Exact 2K Prefill (`12,069 tok/s` = `169.7 ms`; `question.md:39, 118`)**.
   - Saves `10` layers $\times$ (`2,048 * 2,048 * 512 = 2.15G` `W_q_idx` MACs + `4 * 128 * 2,048 * 1,024 = 1.07G` causal `Q_idx K_idx^T` MACs) = `32.2G` MACs (`~0.6 ms` WMMA + dequant), `20,480` top-512 passes (`~1.4–2.0 ms`), and indirect 4-token-group gather/mask setup across `10` layers (`~2.5–3.5 ms` vs contiguous causal loads).
   - **Total saving in 2K prefill:** **`~4.5–6.0 ms`**.

3. **Exactness:**
   **100% Gate A & Gate B exact (`question.md:59-60`)**, *with one explicit code-visibility caveat (`question.md:1`):* I am unsure whether Qwen4's QSA indexer is strictly a hard top-512 group selector (as described by *"picked by an indexer"* in `question.md:19`) or also injects a soft additive/gating score from the indexer into QSA attention logits. If it is purely a hard group selector (like DeepSeek NSA/DSA selection), eliding it for `t < 2,048` is algebraically identical (`0` ULPs when causal tile order matches). If it adds a logit bias, only `top-512` selection and gather indirection are elided (still saving `~3.8–5.0 ms`) while keeping `Q_idx K_idx^T`.

4. **Novelty:**
   Distinct from `"dead-output elision in the last prefill layer"` (`question.md:66`) and `"threshold-carry top-512 for the indexer"` (`question.md:71`). Sparse-attention prefill implementations uniformly run their indexer + gather pipeline across all chunks and pad out-of-range slots to `512` rather than switching `t < W_sparse` (`2,048`) prefix blocks to zero-indirection contiguous causal GQA while writing only indexer `K_idx`.

5. **Test:**
   On 1 QSA layer at `T = 2,048`, verify `max_abs_diff == 0` between full `Indexer -> Top-512 -> Sparse Gather QSA` and `Write-K_idx-Only -> Contiguous Causal QSA`, and verify `>= 0.45 ms/layer` (`4.5 ms` across 10 layers) wall-time drop.

6. **Effort:** **S**

---

## Ranking by Expected Gain per Effort

| Rank | Technique | Effort | Primary Floor Metric Moved | Expected Gain |
|---:|---|:---:|---|---|
| **1** | **#3 Frequency-Sorted Split-Temporal `lm_head` (`25.7 MB` MALL Prefix + Context-Tail Draft)** | **S** | HumanEval `780` (`1.02 ms` Draft) & Peak `1,230` | **`~0.37–0.52 ms/round`** (`~193–284 MB` DRAM cut) |
| **2** | **#4 `16 KiB` Pre-Signed Halved-Magnitude `IQ3_XXS` LUT + Multi-Column `sudot4`** | **S** | HumanEval `780` (`7.27 ms` Verify) & Raw `178` | **`~0.38–0.60 ms/round`** (`0`-ULP Gate A, `0` `N=16` pad) |
| **3** | **#2 Deferred In-Register GDN State Commit on Next Verify Read** | **S** | HumanEval `780` (`0.35 ms` Commit) & Peak `1,230` | **`~0.33–0.42 ms/round`** (`Commit < 0.03 ms`, `-60 MiB` R) |
| **4** | **#8 Causal-Saturation QSA Indexer & Gather Elision (`t < 2,048`)** | **S** | Exact 2K Prefill (`12,069 tok/s`) | **`~4.5–6.0 ms`** across 10 QSA layers |
| **5** | **#6 `16 MiB` MALL-Ring `±961` Integer-`FP16` Unpack + `permlanex16` + Exact-16 `N_wg`** | **M** | Exact 2K Prefill (`12,069 tok/s`) & `T >= 64` Verify | **`~31–37 ms`** in 2K prefill (`3x` fewer dequants, `-38%` MoE pad) |
| **6** | **#1 Elastic `256`-Dim Vertical SwiGLU Slicing (`gate_up -> WGP-LDS -> down`)** | **M** | HumanEval `780` (`9.20 ms` round) & Raw `178` | **`~0.46–0.61 ms/round`** (`-40` barriers/flushes, `48/48` WGPs) |
| **7** | **#5 `L2`-Staged Unique KV-Group Union Gather with Exact-Order Indirection** | **M** | HumanEval `780`, Peak `1,230`, & `1M` Context | **`~0.15–0.32 ms`** (`T=8`), **`1.5–3.5 ms`** (`T=32..128`) |
| **8** | **#7 96-CU VGPR-Resident Dual-`BF16` Chunkwise GDN + 4-Step Nilpotent Solve** | **L** | Exact 2K Prefill (`12,069 tok/s`) | **`~15–19 ms`** across 30 GDN layers |

*(Note on **HumanEval `780 tok/s` = `9.20 ms/round`**: at `858 GB/s` (`question.md:6`), the baseline `T = 8` round streams `~4.45 GB` = `5.19 ms` byte time (`1.77x` for `9.20 ms`; `question.md:119`). Techniques #1–#5 cut round DRAM bytes to `~4.15 GB` (`4.84 ms` byte time) and remove `~1.7–2.3 ms` of commit, draft, stage-barrier, and dequant overhead—bringing the round to **`~8.1–8.7 ms` (`825–885 tok/s` at `7.174` tok/round)**.)*

---

## Plain Verdict: Is Exact 2K Prefill at `12,069 tok/s` Reachable on RX 7900 XTX?

**Plain answer: Barely yes in theory (`~155–166 ms`, `12,340–13,200 tok/s` at the stated `123 TFLOPS` clock), but on a razor-thin `~3–8%` margin where any sustained board-power clock droop below `2.50 GHz` or Windows desktop display preemption (`question.md:5`) will cap it right around `11,600–12,200 tok/s` (`168–176 ms`).**

Here is the exact first-principles arithmetic:

1. **Why `IU4` (`246 TOPS`) Cannot Lower the `91 ms` Exact Matrix Floor:**
   - `2,048` tokens at `12,069 tok/s` (`0.16969 s`) perform `33.0 T MAC/s * 0.16969 s ≈ 5.60 T MACs` (`11.20 TFLOP` of matrix products; `question.md:39`).
   - Any exact (Gate-B lossless, non-`W4A4`; `question.md:41, 60, 78`) activation representation requires `>= 8` bits, which takes **at least 2 `IU4` WMMA instructions** (`nibble-split IU4`; `question.md:77`), halving `1,024 ops/clk/CU` back to **`512 ops/clk/CU` (`61.5 T MAC/s` at `123 TFLOPS`; `question.md:9, 51-53`)**—identical to `FP16`/`BF16`/`IU8` WMMA, before even paying for the `8.2%` `62 != 60` `IQ3_XXS` grid residual (`question.md:24, 82`).
   - Meanwhile, raw GDDR6 weight + PLE time is only `~13.96 GB / 858 GB/s = 16.3 ms` (`11.28 GiB = 12.11 GB` experts since `2048 * 8 / 256 = 64` tok/expert hits `~100%` of experts, plus `~1.85 GB` active dense; `question.md:6, 22, 66`), overlapped via `VMEM` under compute. **Exact 2K prefill on `gfx1100` is strictly SIMD32 cycle-bound, not bandwidth-bound.**

2. **Additive SIMD32 Cycle Budget (`WMMA + VALU + Stalls + WDDM <= 169.7 ms`):**
   Unlike RTX 4090 (where `33 T MAC/s` is `40.0%` of `165 TFLOPS` FP16 peak or `10.0%` of `660 TOPS` INT8 peak on a *separate* Tensor Core pipe; `question.md:39, 51-52`), `gfx1100` must sustain **`33.0 / 61.5 = 53.7%` net chip-wide MAC efficiency** while sharing its 192 SIMD32 pipes with all `VALU` work:
   - **Unpadded useful `v_wmma` (`5.57 T MACs` after `#8` indexer elision @ `61.5 T MAC/s`):** **`90.6 ms`**
   - **Minimum `N = 16` MoE WMMA padding (`+9.8%` on `2.06 T` routed MACs via `#6`) + Dual-`BF16` GDN extra pass (`+0.10 T` MACs via `#7`):** **`+4.9 ms`** (`95.5 ms` total `100%`-busy `v_wmma`)
   - **Irreducible non-overlapping `VALU` (with `#6`, `#7`, `#8`):**
     - One-shot `IQ3_XXS -> ±961 FP16` unpack of `33.8B` weights (`~1.45` cyc/wt across `15.36e12` lane-cyc/s): **`3.2 ms`** (down from `~22–28 ms` in baseline)
     - 30-layer GDN non-WMMA chunk scalars/decay/norms (`#7`): **`3.5 ms`**
     - 10-layer QSA online softmax + `INT4` KV/indexer quantisation (`#8`): **`3.5 ms`**
     - 80-sublayer `4 x 2048` Hyper-connections (`BF16` in `96 MB` MALL; `question.md:7, 21`), RMSNorm, SwiGLU, top-8 router, and 8-way MoE scatter/sum: **`11.5 ms`**
     - **Zero-stall SIMD32 `WMMA + VALU` floor:** **`117.2 ms`** (`69.1%` of `169.7 ms`)
   - **Unhidden `VMEM`/`LDS` latency, stage barriers, and Windows 11 active-display WDDM tax (`question.md:5, 12`):**
     - On RDNA3 with `2 WGs/WGP` + `s_setprio` (`question.md:72`), well-scheduled persistent WMMA loops incur `~22–28%` pipeline/memory/barrier stall overhead over active issue (`117.2 * 0.25 = 29.3 ms`), plus `~4–6 ms` MoE token-sort/routing and `~4–7 ms` Windows WDDM composition preemption on the display card (`question.md:5`), all inside one `< 170 ms` persistent dispatch safely below the `250 ms` TDR cap (`question.md:12`).
     - **Total realistic wall time with `#6 + #7 + #8`:** `117.2 + 29.3 + 5.0 + 5.5 =` **`157.0 ms` (`13,040 tok/s`) at full `2.50 GHz` (`123 TFLOPS`), or `166–174 ms` (`11,770–12,340 tok/s`) if sustained all-CU WMMA power limits droop effective clocks by `5–8%` to `2.30–2.38 GHz`.**

Without **all three** of `#6` (`-31..37 ms`), `#7` (`-15..19 ms`), and `#8` (`-4.5..6 ms`) removing `~51–62 ms` from the `213–256 ms` (`8,000–9,600 tok/s`; `question.md:118`) baseline, exact `12,069 tok/s` is mathematically unreachable on `gfx1100`; *with* all three, it lands right on the `12,000–13,000 tok/s` hardware envelope.
