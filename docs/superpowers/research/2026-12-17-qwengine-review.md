# qwengine review: what transfers to the gfx1100 port

Date: 2026-12-17.
Repo: `satellitedown/qwengine`, `main` at `40c0f48` (2026-12-16), Apache-2.0.
All references are `path:line` at that commit, unless they start with `csrc/` or `docs/` (ours).
Read through the GitHub API only. Nothing was cloned, built or run.
Speeds are their README figures or my arithmetic from the code. None are our measurements.

## Bottom line

- qwengine is a careful NVIDIA engine for the same model. Its raw-decode edge on the 4090 (222 vs our 178 tok/s) comes from better bandwidth use per byte. It doesn't come from PDL or fewer launches:
  - PDL and clusters are off on the 4090 (`src/core/device.h:21-26`).
  - It launches about 680 kernels per plain step, more than our 418 stages.
- The headline 1,618 tok/s replays a cached answer. The bench repeats one greedy prompt, and the suffix cache stores the warmup's answer (`apps/bench/qwengine_bench.cpp:77-108`, `src/engine/engine.cpp:1092-1094`). It can't be compared with our HumanEval-164 average.
- Their "100% lossless" is weaker than our Gate A. Different verify widths run different kernels with different FP32 summation orders (`src/kernels/linear/linear.h:42-44`). Spec output is exact against the verify step's own math, but it isn't token-identical to no-spec decode.
- Their verify is a linear chain of up to 8 tokens, not a tree.
- Five ideas worth taking are ranked in section 9:
  1. the GDN deferred fold
  2. side branches inside the step
  3. Hadamard-rotated 4-bit KV
  4. the verify-width cost model and a host suffix ring
  5. the draft-vocab context supplement
- One thing they advertise we already do: selector codebooks in host RAM (`csrc/engine_iq.cu:1530`).

## 0. Their claims against the code

| Claim (README) | Status | Evidence |
|---|---|---|
| 4090: 222 tok/s no-spec | Not verifiable (no logs in the repo). Plausible from the code. | `README.md:78-85` |
| 4090: 644 tok/s DFlash2, coding-turn1 | Not verifiable. It's unclear whether the suffix cache was on. Its ratio to no-spec (2.9x) is closer to the 5090's uncached ratio (2.7x) than its cached one (4.0x). | `README.md:82` |
| 4090: 11.3K prompt tok/s at 4096 | Not verifiable. Below our 12,069 at 2K on the same card. | `README.md:84` |
| 5090: 1,618 tok/s | Mechanism verified: a warm replay of the warmup's identical greedy answer (section 7). | `qwengine_bench.cpp:43-46, 77-108`; `engine.cpp:1092-1094` |
| 5090: 32K prompt tok/s | Uses sm_120a FP4 MMA with 2-term activations, about 0.9% activation RMS error by their own comment. NVIDIA-only and lossy. | `src/kernels/moe/moe_prefill.cu:827-832, 1515-1529` |
| `--ctx auto` demand-paged KV | Verified. Host-side growth in 4,096-token steps. It lives in `state.cpp`, not `arena.cu`. | `src/model/state.h:55-73`; `src/model/state.cpp:18-19, 492-509` |
| Codebooks in pinned host RAM | Verified. 2 x [248320][256] BF16 = 242.5 MiB, zero-copy on 24 GB cards. | `src/model/dflash_weights.cpp:244-271, 329-346` |
| DMTP +8-13% at 256K | Not verifiable. Needs a third-party checkpoint. | `src/kernels/dflash/dmtp.h:3-12` |
| "PRMT NVFP4" on sm_89 | Verified. An in-register byte-permute lookup table, about 1.75 instructions per weight. | `src/kernels/common/nvfp4_codec.cuh:1-9, 89-107` |
| "100% lossless" | True only in the usual speculative sense. Not batch-invariant across widths. | `linear.h:42-44`; `src/kernels/gr/gr.h:30-33`; `src/model/forward.cpp:152-162` |
| `pp32768 + tg256`: 843 / 835 tok/s | Inflated. The prompt is the README repeated, so drafts hit (section 7). | `apps/bench/qwengine_bench_support.cpp:271-301` |

Many comments describe an older model ("Qwen3.8-Flash-Next", hidden 2560, 36 GDN layers), for example `src/kernels/gdn/gdn.h:3`, `linear.h:3-18`, `src/kernels/qsa/qsa.h:3`, `src/kernels/gr/gr.cu:31` and `src/kernels/common/l2.cuh:3`. The constants are right for Qwen4. Treat their comments as hints and check the code.

## 1. Decode step structure

### Graphs and streams

- One CUDA graph per step width T = 1..8, with separate banks for greedy and sampled (`src/model/step_graph.h:3-7, 105-107`). Every width is captured at warmup (`src/model/step_graph.cpp:121-154`).
- One step graph holds:
  - input copy from mapped host memory, then embed
  - the 40 layers
  - final mixer, lm_head, then accept or sample
  - GDN and PLE fold bookkeeping, then drafting
  - output copy to mapped host memory (`step_graph.cpp:274-400`)
- The host does one launch and one sync per step (`step_graph.cpp:552-567`).
- Three streams are captured into the graph:
  - main
  - an aux stream for side branches, joined by events (`forward.cpp:62-93`)
  - a lowest-priority background stream for drafter work and folds (`src/core/device.cu:95-99`; `step_graph.cpp:291-311, 353-366`)
- Side branches at T <= 8:
  - the GDN `ab` projection beside `qkvz` (`forward.cpp:237-241`)
  - the attention indexer branch beside `qkv` (`forward.cpp:314-322`)
  - the shared expert beside the router (`forward.cpp:424-444`)
  - the PLE value projection beside the key projection (`forward.cpp:216-224`)
  - the DFlash2 context projection after layer 36, hidden behind layers 37-39 and lm_head (`step_graph.cpp:291-311`)

### Kernels per layer (T = 1, RTX 4090)

Counted from `forward.cpp:461-492` and the launchers.

| Layer kind | Kernels | Which |
|---|---|---|
| GDN (30 layers) | 16 | GR norm+down and GR up; `ab`, `qkvz`, conv, recurrence (gating fused), out-norm, out (residual write fused); GR norm+down and GR up; shared gate/up, router, shared down, route, expert up, expert down+combine |
| Sparse attention (10 layers) | about 19 | GR x2; indexer projection, prepare, score, select; `qkv`, norm+RoPE+KV append, attention split and merge, `o`; GR x2; MoE x6 |
| Once per step | about 10 | embed, PLE (dequant, K, V, mix), final mixer x2, lm_head, greedy or sample, copies |

That is about 680 kernel nodes per plain step, plus event nodes. It's more than our 418 stages, so launch count is not their edge.

### PDL and persistent kernels

- PDL is wired through every decode kernel (`src/kernels/common/pdl.cuh:1-31`), but only on compute capability 9.0 and up (`device.h:21-23`). On the 4090 (8.9) it compiles to nothing (`pdl.cuh:44-54`).
- Thread-block clusters also need 9.0 (`device.h:24-26`). On the 4090 the fused GR kernel falls back to single CTAs at T <= 2, and to unfused kernels at T >= 3 (`forward.cpp:152-162`).
- There is no persistent kernel.

### Why 222 beats 178 on the 4090

Bytes per plain token, derived from the shapes. FP8 dense is 1 B per weight; NVFP4 is 0.5625 B per weight with scales.

| Part | qwengine (derived) |
|---|---|
| GDN, 30 layers (`qkvz` 12288 x 2048, `out` 2048 x 4096, `ab` in BF16) | 1.01 GB |
| Sparse attention, 10 layers (`qkv` 9216 x 2048, `o`, indexer projection in BF16) | 0.30 GB |
| GR, 2 per layer plus the final mixer (256 x 8192 down, 8192 x 256 up) | 0.34 GB |
| MoE, 40 layers: 8 NVFP4 experts, FP8 shared expert, BF16 router | 0.73 GB |
| lm_head, FP8 248320 x 2048 | 0.51 GB |
| PLE projections | about 0.02 GB |
| GDN state read and write (FP32, 60 MiB) | 0.13 GB |
| **Total** | **about 3.05 GB** |

- At 222 tok/s that is about 680 GB/s, 67% of the 4090's 1,008 GB/s.
- Our design puts a plain token near 2.6 GB of weights at UD-IQ4_XS (`docs/superpowers/specs/2026-12-14-amd-7900xtx-port-design.md:215-224`). 3-bit experts save about 0.17 GB of that, and the same 0.13 GB of GDN state comes on top. At 178 tok/s that is roughly 455-490 GB/s, about 47%.
- So they read about 15-20% more bytes, yet run 25% faster. They get about 1.4x more useful bandwidth per byte.
- At their efficiency, our 2.6 GB on the XTX's 960 GB/s would give about 245 tok/s. That's well above the 178 floor, so per-kernel efficiency is the lever, not bytes.

Likely reasons, inferred from the code and not measured:

1. **Cheap dequant.**
   - FP8 dense is one hardware convert per two weights on sm_89 (`nvfp4_codec.cuh:57-65`).
   - NVFP4 is about 1.75 instructions per weight via PRMT (`nvfp4_codec.cuh:98-107`).
   - GGUF K-quant and IQ dense blocks need more ALU per weight, and at T = 1 that ALU sits on the critical path.
2. **Shape-tuned dense kernels.** There's one file per (N, K) shape, with its own rows, K-split and cache settings (`src/kernels/linear/fp8/shapes/`, 20 files).
3. **Cache hints.**
   - Weights stream with L2 evict-first and L1 no-allocate, so activations and state stay cached (`l2.cuh:3-17`; `src/kernels/moe/moe_decode.cu:39-53`).
   - Their notes include a negative result: pinning 70 MB of router and gate weights made a step 2% slower (`l2.cuh:11-13`).
4. **Side branches** fill the gaps left by small kernels (above).
5. **Fusion.**
   - norm with GR down
   - expert down with the top-8 combine, the shared expert and the 4-stream residual write
   - gating inside the recurrence
   - the GDN fold moved into the next step (section 4)

## 2. Speculative path

### Verify shape

- Linear chain only: an anchor plus up to 7 drafts, T <= 8 (`src/core/model_dims.h:77-79`; `step_graph.h:52-58`). There is no tree.
- KV for all T positions is written in place, and rejected positions are overwritten next step.
- DFlash2:
  - 5 layers, block 8, 7 draft slots.
  - Top-16 candidates per slot from the draft head, then a sequential selector walk with rank-256 predecessor and successor codebooks (`src/kernels/dflash/dflash.h:25-44, 166-177`).
  - It's the same drafter family and the same codebooks as ours (`csrc/kernels_dflash2.cuh:764-843`). Our 8-node tree is already richer.
- Drafter weights ship as BF16 and are quantized at load to NVFP4 (MLP) and FP8 (the rest) (`dflash_weights.cpp:285-327`). That's lossy for the drafter only.

### Choosing the width

- A cost model picks the draft count k that maximizes expected committed tokens per second (`src/engine/speculation.h:3-50`):
  - value = (1 + sum of products of a_j) / L(1 + k)
  - L(T) is learned online from measured step times.
- DFlash2 confidence trim (`src/engine/speculation.cpp:107-144`):
  - Draft j is verified only while (product of earlier draft probabilities) x (slot j's sum of q squared) stays at or above the threshold.
  - The threshold is 0.25 for greedy and 0.35 for sampled, with at least 2 drafts.
  - The rule never looks at the draft's own value, so sampling stays exact (`speculation.cpp:110-112`).

### Cross-request suffix cache

The cache lives in `src/text/prompt_lookup.{h,cpp}`, not in `speculation.cpp`.

- A 65,536-token ring of past outputs, separated by sentinels (`prompt_lookup.h:20-28`; `prompt_lookup.cpp:159-186`).
- Lookup tables: 4-way set-associative, 16,384 sets, one for 8-token windows and one for 4-token windows, evicting the oldest entry (`prompt_lookup.h:72-86`).
- Every finished request is appended to the ring (`engine.cpp:1092-1094`).
- Each round, it proposes up to 7 tokens that followed the same suffix in an earlier output (`prompt_lookup.cpp:231-298`).
- It beats in-context lookup only when in-context has no match, or when history's expected accepted tokens are more than 5% higher (same lines).
- Acceptance estimate (`prompt_lookup.cpp:12-26`):
  - prior of 1 hit to 4 misses
  - decay of 0.9 per round
  - a bonus for long matches
- It only proposes drafts, so it's exact.

### DMTP

- A different drafter checkpoint, `Piggy12/Qwen4-35B-A3B-dmtp` (they cite arXiv 2611.37561).
- How it drafts: the model's native MTP head proposes the first draft, then a 5-layer hyper-connection DFlash2-style block drafts slots 2-7 (`dmtp.h:3-12`).
- Shape: head dim 256, 16 query and 2 KV heads (`dmtp.h:24-61`; `src/model/dmtp_weights.h:3-9`).
- Attention: layers 0-3 use a 2,048-token sliding window. Layer 4 attends the full context, optionally with FP8 KV.
- The full-context layer is the likely source of the +8-13% at 256K. That gain can't be verified here.
- The checkpoint's license isn't stated in this repo.

### How they keep output exact

- **Greedy:** the argmax at each verify position must equal the draft. Ties go to the lower token id.
- **Sampled:** each draft's truncated distribution (up to 20 ids) is stored and used for rejection sampling (`src/kernels/head/head.h:94-122`).
  - The random draw is a counter RNG keyed by (seed, position, purpose) (`head.h:86-87`), so it doesn't depend on batch shape.
  - Proposal shaping (`draft_temp_scale`, `draft_cut`) stays exact, because the shaped distribution is the one recorded (`head.h:60-65`).
- **Lossy opt-in:** `--spec-relaxed` (FLy) is off by default (`engine.cpp:144-178`; `head.h:66-71`).
- **Not batch-invariant:**
  - `linear.h:42-44` says different T may take different kernels and summation orders.
  - On the 4090, GR runs fused at T <= 2 and unfused at T >= 3 (`forward.cpp:152-162`; `gr.h:30-33`).
  - So greedy spec output can differ from greedy no-spec output at near-ties. That fails our Gate A by design. Anything we take must keep our batch-invariant sums.

### Other speculative tricks

- **Draft vocabulary:** 32 special tokens plus the first 32,736 BPE ids, 32,768 in all (`tools/build_draft_vocab.py:1-9, 41-53`).
- **Supplement:** up to 512 recent context tokens outside that vocabulary (`dflash.h:135-164`; `src/model/runtime.cpp:455-501`).
  - Each is scored exactly from its full lm_head row, then merged into the top-16.
  - This keeps rare identifiers from the prompt draftable.
- **Ours, for comparison:** we draft over the first 98,304 ids plus a special-token tail, with no supplement (`csrc/engine_iq.cu:1388-1394, 4654`).

## 3. MoE expert kernels

### Decode and verify, T <= 8 (`src/kernels/moe/moe_decode.cu`)

- **Router:**
  - One warp per token.
  - Top-8 on raw logits first, then a softmax over just those 8 (`:220-284`). That equals softmax, then top-8, then renormalize.
  - Ties go to the lower id through a packed score-and-id key (`src/kernels/common/score_id_order.cuh`).
- **Expert up** (gate and up, then SwiGLU):
  - Grid: 64 row tiles x (T x 8) slots, 128 threads (`:582-584`).
  - Each CTA does 16 weight rows of one expert for all T tokens. Weights are the MMA's 16-wide side and tokens its 8-wide side (`mma.m16n8k16`, `:100-108, 139-209`).
- **Union across tokens:**
  - If several slots chose one expert, only the CTA of the first slot works. The others exit at once (`:305-313`).
  - The leader writes its result to every (token, k) that chose that expert (`:355-384`).
  - So each unique expert's weights are read once per step.
- **Expert down + combine:**
  - One CTA per 16 output rows, 128 CTAs.
  - Warp 0 builds the unique-expert list with ballots (`:422-439`).
  - The CTA then loops over unique experts, 4 in flight, or 2 before sm_90 (`:443-498, 593-603`).
- **Fixed order:**
  - Each (token, k) partial lands in its own shared-memory slot.
  - The final sum runs over k = 0..7 in top-k order, then adds the shared expert, then writes the 4 residual streams (`:501-523`).
  - A token's result doesn't depend on which other tokens share the step.
- **Dequant:** NVFP4 to BF16 by hardware convert (Blackwell) or PRMT (Ada, Ampere), then BF16 MMA with FP32 accumulate.

### Prefill (`src/kernels/moe/moe_prefill.cu`)

- **Tile height by T** (`:94-100`):

  | T | Tile height |
  |---|---|
  | <= 32 | 8 |
  | <= 64 | 16 |
  | <= 256 | 32 |
  | larger | 64 with FP4 MMA (sm_120); otherwise 32 or 128 |

- **Plan:** count tokens per expert, prefix-sum over 256 experts in one CTA, then emit a tile table of {expert, first pair, count} (`:176-238`).
- **Scatter:** pairs are scattered by atomics (`:240-271`). Atomics decide only where a row sits in its tile. Each row's math is unchanged, so results are deterministic.
- **T <= 128:** register-direct grouped kernels, with no shared-memory weight staging (`:536-539, 1469-1505`).
- **Larger T:** a shared-memory GEMM, decoding NVFP4 on the fly into BF16 MMA tiles (`:277-296, 1531-1535`).
  - 128-wide N tiles, K step 64.
  - A 3-stage activation pipeline.
- **sm_120 only:** 2-term NVFP4 activations (x is split into hi + lo) on native FP4 MMA (`:827-832`). Lossy and NVIDIA-only.
- **Combine:** a fixed sum over k = 0..7. It can be fused with the next layer's GR norm so X isn't re-read (`:1275-1277`; `src/kernels/moe/moe.h:86-93`).

### On gfx1100

- WMMA is 16 x 16 x 16, so T <= 8 fills half the token side. At T = 1-8 decode is bandwidth-bound, so the waste matters little.
- The union, the fixed k-order combine and the tile table all transfer as plain HIP.
- We likely have the union already: our design costs a round per distinct expert (`docs/superpowers/specs/2026-12-14-amd-7900xtx-port-design.md:232-241`). It's worth checking that our expert-down stage also loops over unique experts in one CTA per row tile.
- PRMT maps to `v_perm_b32` on RDNA3. It suits 16-entry codes (NVFP4, IQ4_NL), not IQ3_XXS's 256-entry grid, so it doesn't help our 3-bit track.

## 4. GDN

### Recurrence for decode and verify (`src/kernels/gdn/recurrent.cuh`)

- One CTA per (value head, 16-row state tile): 32 x 8 = 256 CTAs of 128 threads (`:20-26, 165-168, 649-652`).
- Each lane holds 4 rows x 4 key columns of FP32 state in registers.
- Every multiply-add is an explicit `fmaf`.
- Decode, verify-record and fold share one code path, so they're bit-identical by design (`:1-6`).

### Verify: records and a deferred fold

- **During verify:** the kernel never writes the recurrent state. Instead it writes records for each column (`gdn.h:20-27, 104-118`):
  - raw conv input
  - raw k and v
  - the gates g and beta
  - stored in two 8-column banks
- **After acceptance:** the commit count stays on the device. The next step's GDN kernel (`recurrent.cuh:199-243, 440-482`; `gdn.h:95-102`; `step_graph.cpp:353-366`):
  1. loads the state
  2. replays the committed columns in registers
  3. writes the folded state once
  4. then runs its own tokens
- **What it saves:** there's no separate fold or commit pass over the 60 MiB state. That's about 126 MB less traffic per round, and one launch.
- **What records cost:** about 29 KB per column per layer, about 7 MB for an 8-token verify. That's small next to the state.

### Prefill (`src/kernels/gdn/prefill.cu`)

- **Method:**
  - Chunk size 64, in WY form (`:1-13, 384`).
  - The system (I + L)[U | W] = [beta v | beta e^G k] is solved by exact FP32 forward substitution. No matrix inverse.
- **Stage 1:** one CTA per (chunk, query/key head). All chunks run in parallel (`:183-204, 744`). Each CTA:
  - normalizes q and k
  - computes K K^T and Q K^T once with BF16 MMA and FP32 accumulate
  - solves WY for both value heads that share the query/key head
- **Stage 2:** one CTA per (value head, 32-row value tile), 128 CTAs (`:403-405, 446, 751`).
  - Each keeps its 32 x 128 slice of S in FP32 registers.
  - It walks the chunks in order.
- **Cache-sized stripes:** stripes of 16 chunks (1,024 tokens) keep the about 28 MiB workspace in L2 between the stages (`:118-124`).
- **Tail:** under 64 tokens it runs a direct per-token kernel (`:33-60`).
- **Versus ours:** our IQ engine already uses chunk-64 WY. Two things are new for us:
  - stripes sized to a cache (here, the XTX's 96 MB Infinity Cache)
  - one prepare shared by the two value heads of a query/key head

## 5. `src/kernels/gr/gr.cu`

- "gr" means gated residual, the model's hyper-connection read side. The residual is 4 streams of 2,048 (`model_dims.h:11-12, 26-28`).
- Each read does (`gr.h:3-8, 26-34`; `linear.h:29-30`):
  1. an RMSNorm of each stream
  2. an inject GEMV that gives the 4 stream weights
  3. a 256-row FP8 down projection with silu/4
  4. an up projection that mixes the streams back
- There are two reads per layer, plus the final mixer.
- **sm_90 and up:** 4-CTA clusters, one CTA per stream, with partials meeting over distributed shared memory (`gr.cu:217-224, 415-422, 596-598`). NVIDIA-only.
- **Ampere and Ada:** single-CTA kernels (`gr.cu:621-641, 926-940`).
  - Each CTA recomputes the norm of all 4 streams and does 2 down rows.
  - 128 CTAs fill a 4090 in one wave.
  - This saves 80 launches per step (`forward.cpp:152-154`).
  - It transfers to gfx1100 as is (96 CUs).
- **Invariance caveat:** at T >= 3 the Ada path switches to unfused kernels, which breaks batch invariance (section 2).

## 6. Memory

### Demand-paged KV (`--ctx auto`)

- **Where it lives:** not in `src/core/arena.cu`, which is a plain `cudaMalloc` bump allocator (`arena.cu:142-156, 197-222`). It's in `src/model/state.{h,cpp}`.
- **How it grows:**
  - It reserves virtual addresses for the full capacity.
  - It maps the first 4,096 tokens, then grows in 4,096-token steps (`state.cpp:18-19, 492-509`).
  - Only position-indexed planes are mapped: KV, indexer keys and the DMTP full-context KV (`state.h:44-50, 55-73`; `state.cpp:218-260`).
- **Per-step cost:**
  - Growth runs on the host before a step (`step_graph.cpp:485-486`).
  - Addresses don't move, so captured graphs stay valid. In steady state a step pays nothing.
  - Each growth calls the driver (`cuMemCreate`, `cuMemMap`, `cuMemSetAccess`), loaded via `cudaGetDriverEntryPoint` (`state.cpp:23-70`). That cost isn't measured.
  - Mappings never shrink within a session.
- **On our port:**
  - HIP has the same calls (`hipMemAddressReserve`, `hipMemCreate`, `hipMemMap`, `hipMemSetAccess`), but support on the Windows HIP SDK is unverified. Check `hipDeviceAttributeVirtualMemoryManagementSupported` first.
  - It saves startup VRAM. It doesn't move a speed floor.

### PLE store

- **Table:** FP8, 160,003,584 rows x 128 B = 20.48 GB, in 128 shards (`src/io/ple_store.h:3-19`). Rows are picked by bigram and trigram hashes of the last tokens.
- **Default placement:** shards are memory-mapped read-only in host RAM (`src/io/ple_store.cpp:174-201`). On GPUs with 48 GB or more, the table is uploaded to VRAM (`ple_store.h:8-9`).
- **Opt-in INT4** (`QWENGINE_PLE_INT4=1`) (`ple_store.h:38-43`; `ple_store.cpp:170-175, 258-334`):
  - Re-quantizes to 72 B rows (64 B of INT4 plus 8 B of FP8 group-16 scales), held in anonymous RAM: 10.73 GiB.
  - That's the same size as our 11.5 GB table.
  - It's lossy against the FP8 source.
- **Per step** (`step_graph.cpp:521-566`; `ple_store.h:113-118`; `src/kernels/ple/ple.cu:57-66, 73-84`):
  1. Worker threads gather the T x 16 rows into a pinned, device-mapped staging buffer while the graph launches.
  2. The PLE dequant kernel spins on a host-written sequence flag (acquire load plus nanosleep) before it reads the rows.
  3. Layer 0 runs during the gather.
- **Prewarm:** an idle-only page-cache prewarm thread pauses during inference (`ple_store.cpp:353-413`).
- **On our port:**
  - The flag spin needs fine-grained coherent host memory and system-scope atomics.
  - A stalled gather (a page fault) would keep a kernel spinning past our 250 ms TDR rule, so it would need a bounded wait.
  - The gain is tens of microseconds per step. Low priority.

### Selector codebooks in host RAM

- 2 x [248,320][256] BF16 = 242.5 MiB (`dflash_weights.cpp:244-271, 329-346`).
- Kept in VRAM when free VRAM allows, otherwise registered as zero-copy host memory.
- The selector reads 16 rows per slot per step, so PCIe traffic is about 115 KB per step.
- We already do this ("0-VRAM UVA codebooks", `csrc/engine_iq.cu:1530`). Nothing new for us.

## 7. Their benchmark method (`apps/bench`)

### What `--coding-chat` measures

- **Prompt:** one fixed prompt, "Write a C function that reverses a singly linked list...". Turn 2 adds the turn-1 answer and asks for a doubly linked list (`qwengine_bench.cpp:77-108`).
- **Settings:**
  - greedy (`:43-45`)
  - exactly n_gen tokens, with no stop (`:46`)
  - prefix reuse off (`:38`)
- **Defaults:** n_gen 256, 3 repetitions, 1 warmup (`apps/bench/qwengine_bench_support.h:21-23`). The README command sets none of these (`README.md:205-208`).
- **Decode rate:** (generated - 1) / decode seconds, averaged over repetitions (`qwengine_bench_support.cpp:344-350`).

### Why 1,618 depends on a warm cache

1. The warmup run produces the answer.
2. That answer is recorded in the suffix ring (`engine.cpp:1092-1094`).
3. Each measured repetition sends the same greedy prompt, so it reproduces the same 256 tokens.
4. The ring then proposes the next 7 tokens exactly, nearly every step. That's about 8 tokens per step: a replay of a cached answer.

The uncached DFlash2 figure (1,100 on the 5090) is the honest one. It's still one prompt and 256 tokens, not a 164-prompt average.

### The prompt-length tests

- `pp512` to `pp32768` build the prompt from the repo's README and `docs/*.md`, repeated to length (`qwengine_bench_support.cpp:271-301`).
- The repo has no `docs/` folder, so a 32K prompt is about ten copies of the README. Its continuation is easy to draft.
- That's why 32K-prompt decode on the 4090 (843 MTP / 835 DFlash2 tok/s) beats coding-turn1 (420 / 644).

### Side by side

| | qwengine coding-turn1 | Our HumanEval-164 |
|---|---|---|
| Prompts | 1, fixed | 164 distinct |
| Tokens measured | 256 | full answers |
| Repeats | 1 warmup + 3 runs of the same prompt | each prompt once |
| Cross-request cache | on by default, warm after the warmup | none |
| Parity check | none | Gate A, 164/164 0-diff |

## 8. License and attribution

- qwengine is Apache-2.0 (`LICENSE`). So is qwen4_fast (our `LICENSE`). They're compatible.
- qwengine is itself derived from fngine, ingine, Cinference and NInfer, all Apache-2.0 (`NOTICE:4-23`).
- Copied files carry provenance headers, for example `src/core/decode_graph.cpp:1-3`, `recurrent.cuh:1`, `moe_decode.cu:1-5` and `src/text/prompt_lookup.cpp:1`.
- Copying or adapting their code requires, under Section 4 of the license:
  - (a) shipping the Apache-2.0 text
  - (b) marking each changed file as changed
  - (c) keeping their copyright and attribution headers
  - (d) adding a NOTICE file with the parts of their NOTICE that apply: the qwengine lines plus the upstream chain the copied file came from. We have no NOTICE file today.
- Reimplementing an idea from this report without copying code carries no license duty. A credit line in the design doc is good practice.
- Section 3 grants a patent license from contributors. It ends for anyone who sues over patents in the work.
- Vendored libraries are MIT (`NOTICE:31-45`) and matter only if copied: cpp-httplib, nlohmann/json, spdlog, utf8proc, stb, llama-jinja.
- Model weights aren't covered (`NOTICE:47-49`). The DMTP checkpoint's license isn't stated in this repo.

## 9. What transfers, ranked

Columns:
- **gfx1100 / Windows:** whether it ports.
- **Gate A:** whether it keeps token-exact output.
- **Floor metric:** the floor item it could move, and a rough size.

| # | Idea | Where (theirs) | gfx1100 / Windows | Gate A | Floor metric |
|---|---|---|---|---|---|
| 1 | GDN deferred fold: verify writes records; the next step folds the accepted columns in registers and writes state once | `recurrent.cuh:199-243, 440-482`; `gdn.h:95-118` | Yes, plain HIP. Use double-buffered plain loads instead of `cp.async`. | Yes, if fold and step share one `fmaf` sequence, as theirs do | HumanEval average and peak. About 126 MB less state traffic per round, about 0.15 ms at 860 GB/s (1-2% of a 9 ms round), plus one less pass. With our tree, the fold replays the accepted path's records in order. |
| 2 | Side branches inside the step: router beside the shared expert, `ab` beside `qkvz`, indexer beside `qkv`, PLE V beside K, drafter context K/V behind the last layers | `forward.cpp:216-224, 237-241, 314-322, 424-444`; `step_graph.cpp:291-311` | Likely. HIP graph capture supports event fork and join, or we can run them as parallel lanes in our task tape. Not verified on the Windows HIP SDK. | Yes, kernels and sums are unchanged | Raw decode (178). A few percent, unmeasured. Most useful where one kernel can't fill 96 CUs (router, `ab`, indexer projection at T = 1). |
| 3 | Hadamard-rotate K and V (normalized, 256 wide) before 4-bit KV; rotate q, inverse-rotate the output | `src/kernels/qsa/kv_append.cu:30-92`; `qsa.h:48-56, 158-161`; `src/kernels/qsa/hadamard_d256.cuh` | Yes, pure math (8 butterfly stages) | Yes, both modes read the same cache. Needs Gate B. | 1M context quality at 4-bit. Maybe 4-bit KV at 512K, saving about 2.8 GiB of VRAM. Little speed, since sparse attention reads at most 2,051 keys per query. Their K4V4 is 288 B per head per token, 5.625 GiB at 1M: the same budget as ours. |
| 4 | Verify-width cost model with online L(T) and the confidence trim; a host ring of past outputs | `speculation.h:3-50`; `speculation.cpp:107-144`; `prompt_lookup.cpp:159-298` | Yes, host C++ | Yes, these only propose drafts | HumanEval average, small to moderate, unmeasured. The ring helps repeated agent work; HumanEval prompts are distinct. Never quote a ring number against the floor unless the cache is cold, or the owner accepts warm runs. Their 1,618 is exactly that trap. |
| 5 | Draft-vocab supplement: score up to 512 context tokens outside the compact draft vocab with exact full-head rows, and merge them into the top-16 | `dflash.h:135-164`; `runtime.cpp:455-501` | Yes | Yes, it only proposes drafts | HumanEval acceptance on rare identifiers (ids above 98,304), unmeasured. Costs about 1 MB per draft step. It could also let us shrink the compact head below 98K ids. |
| 6 | Single-CTA fused GR norm + down, where each CTA recomputes the 4-stream norm | `gr.cu:621-641, 926-940` | Yes | Only if it's used at every T. Their switch at T >= 3 breaks invariance. | Raw decode; saves 80 launches per step. First check whether our GR stage already fuses this. |
| 7 | Stream weights past the cache; keep small re-read data cached | `l2.cuh:3-17` | Partly. Non-temporal loads (`__builtin_nontemporal_load`) affect L2. The Infinity Cache policy isn't directly controllable. | Yes | Raw decode, small. Note their measured negative result on pinning router and gate weights (`l2.cuh:11-13`). |
| 8 | VMM demand-paged KV | `state.cpp:218-260, 492-509` | Unverified on Windows HIP | Yes | None of the floors. Startup VRAM only. |
| 9 | PLE gather overlapped with launch, via a GPU spin on a host flag | `step_graph.cpp:521-566`; `ple.cu:57-66` | Risky: a TDR if the gather stalls. Needs a bounded wait. | Yes | Tens of microseconds per step |

### Doesn't transfer (NVIDIA-only)

- PDL (`griddepcontrol`).
- Thread-block clusters and distributed shared memory.
- FP8 and FP4 tensor-core MMA: their FP8 Q K^T in attention, the 2-term FP4 MoE prefill, the A8 E4M3 path.
- Hardware converts for E4M3 and E2M1.
- PTX L2 cache-hint policies.
- `cp.async`: gfx1100 has no async global-to-LDS copy, so use double-buffered plain loads.
- Their prefill speed rests on the 5090's FP4 MMA. On the 4090, their 11.3K at 4096 is below our 12,069 at 2K, so there's nothing to borrow for the prefill floor.

### Already in our engine

- Selector codebooks in host RAM (`csrc/engine_iq.cu:1530`).
- Chunk-64 WY GDN prefill.
- A compact draft head.
- Graph capture per width.

## 10. Checks before adopting anything

- Measure distinct experts per layer in an 8-token verify. It sizes ideas 1 and 2 against the round.
- Confirm that HIP graph capture with two streams really runs the branches concurrently on the Windows HIP SDK.
- For idea 3, run Gate B on 4-bit KV with and without the rotation.
- For idea 4, run HumanEval-164 twice: once with a cold ring, once with a warm ring. Report both, labelled.
