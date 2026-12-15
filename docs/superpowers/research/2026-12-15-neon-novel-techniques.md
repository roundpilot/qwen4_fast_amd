# Neon (Gemini app): its own novel techniques, T1–T12

The owner ran `neon-novel-prompt.md` in a fresh Gemini app chat on 2026-12-15, with no repo access and without Fable's document, and pasted the answer back. Below is that answer in full, lightly condensed.

Model-shape figures are Neon's own assumptions: 10 × [3 GDN + 1 QSA], 4 HC streams, a PLE ("Engram") table consumed at layer 2, QSA 16 Q / 2 KV heads at d = 256, and a published DFlash2 HumanEval acceptance of 4.93. None of them is checked against `csrc/model_format_iq.hpp` yet.

Checked here:
- **T1's "bit-exact" claim is false for one grid value.** `h_iq3xxs_grid` magnitudes are {4, 12, 20, 28, 36, 44, 52, **62**}, so 62 is not 4·(2k+1). Exactness needs a sparse ±2 correction term, for example a third IU4 WMMA on a {−1, 0, +1} residual. Task 25's CI-green grid test pins this set.

## Baseline roofline audit

- **2K prefill: about 11.2 TFLOP in the 169.7 ms budget, so about 66 TFLOPS sustained.** That is over 53% of the FP16/IU8 nameplate, and only IU4 WMMA (246 TOPS) is faster.
  - **Routed MoE:** 4.12 TFLOP. 64 tokens per expert; about 13.1 GB of IQ3_XXS read (15.3 ms of DRAM).
  - **Dense, shared expert and routers:** about 5.9 TFLOP, at about 1.35–1.55 B active parameters per token.
  - **GDN and QSA sequence work:** about 1.2 TFLOP.
- **780 on HumanEval at a published acceptance of 4.93 needs ≤ 6.32 ms per step,** with about 5.3 ms for verify.
  - **Byte cap:** 4.55 GB at 858 GB/s. With 1.88 GB dense, that caps verify at about 52 unique experts per layer.
  - **Naive tree:** a 24-node tree touches about 136 (7.0 GB).
- **1M context:**
  - **KV:** 5.625 GiB INT4, plus 320 MiB for the indexer, plus GDN state, the drafter and workspace.
  - **Total:** with the 15.5 GB trunk, about 21.3–22.3 GiB, right at the WDDM paging cliff.

## Techniques

### T1. Exact lift of IQ3_XXS into IU4 WMMA (W3A8 split-nibble; optional lossy W3A4)

- **Mechanism:**
  - **Weights:** write each weight as s·(2k+1) = 2·q_w + 1, with q_w = k ^ (sign ? 0xF : 0), a signed 4-bit value in [−8, 7].
  - **Lookup:** a 512 B `iq3xxs_k4` table (replicated 4× in LDS). One `v_xor_b32` with the expanded sign mask yields the IU4 B operand.
  - **Mode A, exact W3A8:**
    - Split each activation a = 16·a_hi + a_lo, with a_hi signed and a_lo unsigned.
    - Issue two WMMAs with their own sign flags: C_hi = wmma(signed a_hi, signed q_w) and C_lo = wmma(unsigned a_lo, signed q_w).
    - Accumulate two K = 16 steps, then apply acc += d_sub·(32·C_hi + 2·C_lo + S_a), with S_a = Σa over the 32 sub-block activations.
  - **Mode B, lossy W3A4 (routed experts only):** a Hadamard-32 rotation or group-32 symmetric int4 activations, with outlier fallback to Mode A. It drops C_lo and runs at 1,024 ops/clk/CU.
- **Gain:**
  - **Mode A:** MoE prefill from about 118 ms (FP16 dequant) to 48–55 ms.
  - **Mode B:** 26–30 ms.
- **Exactness:** Mode A is claimed bit-exact; see the check above, since magnitude 62 needs a correction. Mode B is lossy and needs Gate B, with a per-layer fallback to Mode A.
- **Test:** a microbenchmark at M = 64, N = 512, K = 2048 with 256 experts, measuring TOPS, VGPRs and maximum error against FP32.
- **Effort:** M.

### T2. Two workgroups per WGP with s_setprio ping-pong for quantized WMMA

- **Mechanism:**
  - Use 4-wave workgroups with LDS ≤ 32–64 KiB and ≤ 96 VGPRs, so two workgroups co-reside on each WGP.
  - Raise `s_setprio(1)` around the WMMA burst and drop to 0 before the next tile's global loads, LDS lookups and unpack. The arbiter then overlaps one workgroup's WMMA with the other's memory and VALU work, with no cross-workgroup barriers.
- **Gain:** quantized WMMA efficiency from about 55% to 72–78% over about 10 TFLOP. That saves 25–35 ms of prefill, roughly +1,500–2,200 tok/s at 2K.
- **Exactness:** exact; it's a scheduling hint only.
- **Test:** sweep 1 workgroup × 8 waves against 2 × 4, with and without setprio, on the T1 shape and a dense 2048×4096×2048 GEMM, reading RGP counters.
- **Effort:** S.

### T3. Register-resident fused epilogue: output GEMM, 4-stream HC update, RMSNorm and next-block quantisation

- **Mechanism:**
  - Run 16 waves per WGP for each 16-row tile of `o_proj` and `down_proj` (H = 2048). Each wave owns 128 columns, about 96 VGPRs.
  - **In the epilogue, with no global round trip:**
    - load the 4 HC stream values
    - update all 4 streams
    - compute the next block's collapsed input and x²
    - run one LDS cross-wave reduction for RMSNorm, absmax and S_a
  - **Writes:** the updated HC streams, plus the pre-quantised activations for the next GEMM.
- **Gain:**
  - **Prefill:** about 5.1 GB of HC, norm and quant traffic and about 160 dispatches removed, saving about 7.5–8.5 ms.
  - **Decode:** about 1.5–3.0 ms per token.
- **Exactness:** the same FP32 math, so exact.
- **Test:** `o_proj` plus separate HC, norm and quant kernels, against the fused kernel. Error under 1e-4, with wall time and Infinity Cache traffic.
- **Effort:** M.

### T4. Block-16 WMMA WY inversion and a Blelloch matrix prefix scan for GDN prefill

- **Mechanism:**
  - **Kernel 1:** one workgroup per (head, chunk), 1,024 at 2K, so all CUs are busy.
    - Build the 64×64 decay-weighted Gram matrix in LDS.
    - Invert (I + A) by a 3-level block-16 WMMA inversion (about 12 WMMAs).
    - Emit each chunk's affine transition (M_c, B_c): 128×128 FP16, 32 MiB in total, which stays in the Infinity Cache.
  - **Kernel 2:** a 5-level Blelloch up/down-sweep over the 32 chunks, using (M2, B2)∘(M1, B1) = (M1·M2, B1·M2 + B2). The output O_c is fused into the final down-sweep.
- **Gain:** about 7–10 ms for all 30 GDN layers, against 35–65 ms for the serial chunk loop: 30–55 ms saved.
- **Exactness:** the algebra is exact, but the summation order differs from the sequential recurrence. Neon calls it a Gate B check (KLD at 2K). Gate A is unaffected, since decode is single-step.
- **Test:** one GDN layer, serial against kernels 1 and 2, with the error against an FP32 sequential scan.
- **Effort:** L.

### T5. Shader-array-affine longest-first MoE queues, fused Gate+Up+SwiGLU+Down in 16 KiB of LDS, and deterministic slot reduction

- **Mechanism:**
  - **Fused FFN:** in 16-token slices, gate and up go into 16 KiB of LDS, SiLU·up and quantisation run in registers, and down is computed from LDS. The SwiGLU intermediate never reaches DRAM.
  - **Queues:**
    - Sort the active experts by token count, longest first.
    - Shard them into 12 per-shader-array queues; the queue id comes from `s_getreg(HW_REG_HW_ID1)`.
    - The 4 WGPs of a shader array share one hot expert through its 256 KB GL1, and idle arrays steal cold experts.
  - **Slot reduction:** each (token, slot 0..7) output goes to a fixed-slot buffer ([N, 8, 2048], 64 MiB, which fits in the Infinity Cache), summed in fixed order 0..7 by the T3 epilogue. No atomicAdd.
- **Gain:** about 12–18 ms in 2K prefill and 0.25–0.4 ms per verify step.
- **Exactness:** exact, and it removes atomic non-determinism.
- **Test:** a Zipf-distributed 256-expert layer from a real HumanEval routing histogram. Wall time, GL1 and L2 hit rates, and bit-equality over 10 runs.
- **Effort:** M.

### T6. Pinning the working set in the Infinity Cache with nontemporal (slc=1) weight loads

- **Mechanism:**
  - **The hot set:**
    - Decode: about 54–64 MiB (GDN state 30, routers 10–20, selected QSA KV 11.5, HC weights and norms 2).
    - Prefill: about 68–72 MiB (HC 32, activations 4–8, GDN transitions 32).
  - **The rule:** mark every weight load with no reuse across layers `__builtin_nontemporal_load`.
    - **Decode:** every routed and dense weight except routers and norms.
    - **Verify:** branch per expert on token count == 1 (nontemporal) against ≥ 2 (cacheable).
    - **Prefill:** nontemporal after an expert's last M tile.
- **Gain:**
  - **Decode and verify:** about 0.08–0.15 ms per step.
  - **Prefill:** about 6–10 ms.
- **Exactness:** exact; it's a cache hint only.
- **Test:** alternate reading a 30 MiB "state" buffer with streaming 2.4 GB of "weights", normal against nontemporal. Check the state's Infinity Cache hit rate goes from about 0% to over 95%.
- **Effort:** S.

### T7. Host PLE ("Engram") reduction on the 9800X3D, overlapped with layers 0–1, with a PCIe sentinel

- **Mechanism:**
  - **Timing:** the table is used at layer 2, so layers 0–1 give a free compute shadow (about 8.5 ms in prefill, 0.25–0.35 ms in decode).
  - **Host work, on an 8-core AVX-512 pool, as soon as the token ids are known:**
    - hash-dedupe the row ids
    - keep a 32 MiB LRU of the about 450K hottest n-grams in the 96 MB 3D V-Cache
    - prefetch, dequantise IQ4_NL, and sum the 16 rows per token on the CPU, sending [N, 128] FP16: 4.4× less over PCIe
  - **Signal:** DMA into a pinned ring and flip a sequence counter. At layer 2, WGP 0 polls it with a system-scope acquire: no stream sync or WDDM fence.
- **Gain:** hides all PLE work. About 1.5–4 ms in prefill (15–30 ms if today's GPU zero-copy reads are uncoalesced) and 0.15–0.4 ms per decode or verify step.
- **Exactness:** exact if the FP32 sum order matches.
- **Test:** gather and dequant-sum 32,768 random IQ4_NL rows from an 11.5 GB buffer, then copy and measure the GPU poll latency. Targets: < 0.3 ms for prefill, < 0.03 ms for verify.
- **Effort:** S.

### T8. Expert-union-budgeted tree builder (MAPUE) with 256-bit popcount expert sets

- **Mechanism:**
  - **Expert sets:** give each of DFlash2's 8×16 candidates a predicted-expert bitset (40 layers × 256 bits = 1,280 B). It comes from a 1.5 MB rank-16 router proxy distilled from DFlash2's hidden states, or, with no training, from an empirical top-8 per token id.
  - **Greedy build:** grow the tree by score(v | T) = p_joint(v) / (ΔE(v | T) + λ), where ΔE is the popcount of new experts across 40 layers (160 popcounts per candidate).
  - **Stop:** at a union budget of about 48–56 experts per layer.
  - **Effect:** keeps the spine and siblings that share experts, and rejects branches that add many experts for little acceptance.
- **Gain:** unique experts per layer from about 115–136 down to about 48–55, so verify reads drop from about 8–8.9 GB to about 4.3–4.7 GB. Neon claims 93–96% of acceptance kept, taking HumanEval from about 530–580 to about 780–860 tok/s.
- **Exactness:** exact; it only chooses which drafts to verify.
- **Test:** offline on 50 HumanEval prompts. Log the 128 candidate probabilities and the real routing masks, then compare acceptance / (1.88 GB + 0.00128 GB × unique experts) for a top-K tree against MAPUE.
- **Effort:** S.

### T9. Rank-1 perturbation tree evaluation and one rank-m commit for the GDN layers

- **Mechanism:**
  - **Identity:** for a tree node u at depth d ≤ 8, S_u = α_cum[u]·S_0 + Σ over u's ancestors of k̃_j·ũ_jᵀ.
  - **Phase 1:** read the frozen S_0 once for all T nodes with WMMA, giving S_0ᵀk and S_0ᵀq.
  - **Phase 2:** one wave per head walks the tree, using ≤ 7 ancestor dot products of length 128.
  - **Phase 3:** after verify, apply one rank-m update to S_0 for the accepted path. No cloning and no rollback.
- **Gain:** GDN tree state traffic from 240–720 MiB down to about 60 MiB, saving about 0.5–1.2 ms per verify step.
- **Exactness:** algebraically exact. Neon says an FP32 commit keeps Gate A, but the summation order differs from sequential single-token decode.
- **Test:** one GDN layer, a random 16-node depth-8 tree, against the per-path FP32 reference.
- **Effort:** M.

### T10. Multi-step persistent daemon with a 150 ms self-yield, suffix bypass and spine collapse

- **Mechanism:**
  - **The daemon:** all 48 WGPs loop over 20–40 decode or verify steps.
  - **Each step boundary:**
    - WGP 0 writes the accepted tokens to a pinned ring.
    - The CPU does the suffix lookup and T7 prep.
    - The CPU rings a GPU-polled doorbell.
  - **Self-yield:** exit cleanly once `s_memrealtime` passes t0 + 150 ms, with a pre-queued relaunch. TdrDelay is untouched.
  - **Fast paths:**
    - **Suffix bypass:** with a suffix match ≥ 12 and anchor p > 0.92, skip DFlash2 and verify a 16-token suffix chain.
    - **Spine collapse:** with a spine joint p > 0.45, collapse to a pure 8-token chain.
- **Gain:**
  - **Overhead:** saves about 0.5–1.0 ms per step of WDDM and cold-launch overhead.
  - **Raw decode:** about 240–300 with T3, T6 and T7.
  - **Peak:** a spine chain gives about 1,475 tok/s and a suffix chain about 1,975.
- **Exactness:** exact; exits happen at step boundaries.
- **Test:** a dummy 48-WGP kernel looping 40 steps with the yield, relaunch and doorbell. No TDR over 10,000 steps; inter-step round trip < 10 µs.
- **Effort:** M.

### T11. Tiered QSA KV with exact-miss micro-DMA, and two-stage IU4 indexer screening

- **Mechanism:**
  - **Tiers:** the full INT4 KV (5.6 GiB) lives in pinned host RAM, with a 3.0 GiB VRAM hot ring. VRAM total is about 19.3 GiB.
  - **Micro-DMA:** run the indexer before Q/K/V projection. About 50–150 missed 4-token pages (120–350 KB) are DMA'd from the host, overlapped with that layer's projections (about 100–150 µs).
  - **IU4 screen:** a 4-bit shadow of the group keys (165 MiB). Screen with IU4 WMMA to the top 1,024, then rescore in FP8 to pick the top 512.
- **Gain:** 1M context at about 19.3 GiB; under 0.05 ms per token stalled. The IU4 screen saves about 0.2 ms in decode and 0.5–0.8 ms in verify.
- **Exactness:** tiering is exact. The IU4 screen is lossy (a true top-512 group could rank below 1,024); measure recall and KLD.
- **Test:** scan 262K groups, FP8→FP16 against IU4 plus rescore (recall and ms), and time a scattered 256 KB H2D DMA overlapped with a GEMM.
- **Effort:** M.

### T12. Prefill-only cumulative-mass top-k truncation (lossy, Gate B)

- **Mechanism:**
  - **Scope:** prefill only. Tokens 0..N−33 drop their trailing experts once the cumulative router mass exceeds τ (about 0.82, with k_min = 4), renormalising the rest.
  - **Kept at full top-8:** the last 32 prompt tokens and all decode.
- **Gain:** routed prefill from 4.12 to about 2.8–3.0 TFLOP, saving about 8–18 ms.
- **Exactness:** speculative and plain decoding both use the same truncated prefill, so Gate A as defined still holds. It is lossy for Gate B, so sweep τ ∈ {0.80, 0.85, 0.90} on HumanEval (≥ 148), GSM8K and KLD.
- **Test:** a 15-line router change, then the quality sweep.
- **Effort:** S.

## Neon's ranking (gain per effort)

| Rank | Technique | Floor metric moved | Exactness | Effort |
|---|---|---|---|---|
| 1 | T8 MAPUE tree | HumanEval 780 | exact | S |
| 2 | T2 setprio ping-pong | prefill | exact | S |
| 3 | T6 nontemporal pinning | all | exact | S |
| 4 | T7 host PLE overlap | all | exact | S |
| 5 | T1 IU4 lift | prefill | A exact (see check), B lossy | M |
| 6 | T10 multi-step daemon | raw decode, peak, HumanEval | exact | M |
| 7 | T12 prefill top-k cut | prefill | lossy | S |
| 8 | T9 GDN rank-1 tree | HumanEval, peak | exact | M |
| 9 | T3 fused epilogue | prefill, decode | exact | M |
| 10 | T5 shader-array MoE queues | prefill, verify | exact | M |
| 11 | T11 tiered KV | 1M | tiering exact, screen lossy | M |
| 12 | T4 GDN prefix scan | prefill | exact (order differs) | L |

## Neon's verdict per floor

| Floor | Neon's verdict |
|---|---|
| Raw decode 178 | Reachable, about 240–300 |
| Peak 1,230 | Reachable, about 1,400–1,950 with spine collapse and suffix bypass |
| HumanEval 148/164 | Reachable; only the lossy options threaten it |
| 1M context | Not safely as pure VRAM on Windows; reachable with T11 tiering |
| HumanEval 780 | Reachable but razor-thin, about 760–860, and only if T8 holds acceptance near 5.0 at about 50 experts per layer and T9 + T10 keep draft and overhead under about 1 ms |
| Prefill 12,069 | Out of reach losslessly: about 9,800–11,200 exact. Borderline (11,500–13,500) only with lossy T1 Mode B plus T12 |

## Measurements Neon asks for before building

1. **Quantisation:** the GSQ-RCO-IQ3_XXS grid, and the GGUF types of every dense and shared tensor.
2. **IU4 rate:** sustained clock and achieved IU4 TOPS against F16 and IU8 at 355 W, plus the IU4 nibble order, probed with an identity matrix.
3. **Nontemporal loads:** whether slc=1 really bypasses Infinity Cache allocation without hurting coalescing or the L0 path.
4. **Paging cliff:** the exact WDDM threshold (hipMalloc in 256 MiB steps, 19–23 GiB, watching bandwidth).
5. **Doorbell and clock:** that a coherent mapped host buffer is visible to a running kernel on Windows, the doorbell latency, and that `s_memrealtime` runs at 100 MHz.
6. **Shader-array ids:** the `HW_REG_HW_ID1` SE and SA bit layout, and whether Windows reserves an array for display.
7. **Drafter on this quant:** acceptance and the per-layer expert union against tree size, plus the router proxy's expert-set recall.
8. **Lossy options:** the Gate B sensitivity of T1 Mode B and T12, each measured separately.
