# New techniques toward the RTX 4090 floor on the RX 7900 XTX

Date: 2026-12-15. Status: design proposal, no product code. Parent: `2026-12-14-amd-7900xtx-port-design.md` (section 2 goal 0 is the floor). Audience: the engineer who plans the port and the reviewer.

Labels:

- **Proven / Derived / Hypothesis** as in the parent spec. Nothing here is a measurement of this engine on AMD.
- Novelty: **New** (not found in the prior-art survey or in a web search), **Partly known** (cited), **Known** (dropped).
- Web sources were checked through search summaries; no paper was read in full. Each claim about a paper is therefore "as summarised".

## 1. The floor in this card's units

Measured on the RTX 4090, IQ3_XXS track (Proven, `benchmarks/multi_gpu/rtx4090/`):

| Item | Value |
|---|---|
| T=1 step | 5.10 ms |
| Verify T=8 / 16 / 32 / 64 / 128 | 7.27 / 10.50 / 13.55 / 20.31 / 33.85 ms |
| Draft, commit | 1.02 ms, 0.35 ms |
| HumanEval-164 | 779.9 tok/s at 7.174 tokens per round, so 9.20 ms per round |
| Peak | 1,230 tok/s at 23.8 tokens per round, so 19.3 ms per round |
| Prefill | 2,048 tokens in 0.170 s |
| Experts at 3-bit | 11.28 GiB, so 1.18 MB per expert, 47 MB per distinct expert across 40 layers |

What that asks of the XTX (Derived):

| Floor | Requirement on this card |
|---|---|
| HumanEval 780 | A full round in 9.20 ms. Round bytes at U=40: dense 2.03 + drafter 0.29 + state 0.25 + experts 1.89 = 4.46 GB, 4.65 ms at 960 GB/s, 5.2 ms at 858. So the round must run within 1.8x to 2.0x of its byte time. Acceptance is already 7.17 of a possible 8: the block size is the ceiling. |
| Raw 178 | 5.62 ms per token against 2.43 GB (2.83 ms at 858 GB/s): 50% of the bandwidth bound. Caminus reaches 57% to 77% on this card. |
| Peak 1,230 | Bursts of 32 and 64 tokens no slower than the 4090's 13.55 and 20.31 ms. Bytes with U at two thirds of independence (109 and 148 experts per layer): 7.5 and 9.3 GB, 8.7 and 10.8 ms at 858 GB/s. Arithmetic: 210 G MAC for T=64 in 20 ms is 10.5 T MAC/s, 17% of the 8-bit peak, with only 3.5 tokens per active expert. |
| Prefill 12,069 | 2,048 x 2.77 G MAC = 5.67 T MAC in 0.170 s: 33.4 T MAC/s. The card's 8-bit and FP16 peak is 56 to 61 T MAC/s (113 to 123 TFLOPS at 2.3 to 2.5 GHz, clock not verified). That is 54% to 59% of peak for products alone. |
| 1M context | 5.95 GiB of 4-bit KV and indexer keys beside the weights. |

Two facts shape everything below.

1. **Verify arithmetic, not only bytes, decides the decode floors.** A T=8 verify is 26.2 G MAC (experts 8.1, GDN 8.1, lm_head 4.1, HC 2.7, QSA 2.2, shared 1.0). The one on-card data point for a multi-column dot kernel is about 1 T MAC/s (Caminus, `attn_output`, 4 tokens in 32.9 us on a 7900 XT; prior-art F2). At that rate a verify takes 26 ms. Dense products in a window must therefore run on WMMA, where a window of 8 fills half a tile.
2. **Prefill has no exact shortcut.** The best published utilisation on this card is about 32% of peak (Derived: Caminus 7,275 tok/s x about 2.7 G MAC per token for Qwen3-30B-A3B, from its public dimensions). The floor needs nearly twice that.

## 2. The coordinator's seeds

**Seed 1, IQ3_XXS on IU4 WMMA: dropped as an exact technique. Two parts survive (N4, N6).**

- Checked against `csrc/ggml_iq_tables.cuh`: every byte of `iq3xxs_grid` is one of 4, 12, 20, 28, 36, 44, 52, 62. So a magnitude is 4 + 8k for k = 0..6, and 62 (not 60) for k = 7.
- With the sign s, a weight is exactly `w = 8m + 4 + 2e`, where m is a signed 4-bit value (m = k for s = +1, m = -k-1 for s = -1) and e is +1 when w = +62, -1 when w = -62, else 0.
- No single 4-bit plane can carry w exactly: the 16 values are not an arithmetic progression. The exact form needs two integer planes (m and e), and an int8 activation needs two nibbles. That is four IU4 tile products per real product against one for IU8. At twice the rate IU4 is still half as fast on full tiles and only ties IU8 when the tile is half empty (T of 8 or less). A sparse side path for e costs about as much as the product it replaces (variable-length work per lane). There is no exact win.
- What survives: the nibble split is exact and useful for operands that are already linear 4-bit (N4), and the m plane alone is a very close approximation of the weights for a prefill-only path (N6).

**Seed 2, exact lm_head argmax by cluster bounds: dropped. A weaker exact variant is kept, low priority (N7).**

- The bound `w.h <= c.h + r|h|` prunes a cluster only when r|h| is below the gap between the best logit and the cluster's centroid score. In 2,048 dimensions a top logit sits at a cosine of roughly 0.1 to 0.3 with its row (Hypothesis, to be measured), while k-means over 248,320 rows leaves cluster radii near 0.9 of the row norm. The bound is three to nine times too loose and skips nothing. Subspace (SVD) bounds fail the same way unless the head is close to low rank.
- A bound on a small residual does work: N7.

**Seed 3, expert prefetch conditioned on the draft: kept in a different form (N1).**

- Running the target's router for drafted tokens early is impossible: the router input at layer L is the hidden state at layer L.
- Predicting from the drafter is not needed. Published work predicts the next layer's experts by applying that layer's router to the current layer's state, with 96% to 97% reported accuracy on other MoE models ([Fate](https://arxiv.org/pdf/2502.12224v1), [HOBBIT](https://arxiv.org/pdf/2411.01433)). So the predictor is known; the new part is where the bytes go and when.
- Prefetch adds no bandwidth. It only pays while the bus is idle, which it is for a large share of a step (N1).

## 3. Techniques

### N1. Load-ahead tape

**Mechanism.**

- Every weight stage on the task tape is split in two tasks: LOAD (read the tile's bytes; no data dependency) and USE (the product; depends on the previous stage).
- A workgroup that finds no ready USE task claims the next LOAD task instead of polling. It reads the bytes into its own LDS when it will also run the USE task, or simply touches them so they sit in L2 and, if compute loads are served from it, the Infinity Cache.
- A credit counter caps bytes loaded ahead at what the stores hold: 12 MiB of LDS (192 workgroups x 64 KiB) is certain; L2 and the 96 MB Infinity Cache depend on the check below.
- Dense weights need no prediction: the next stage's tiles are known. For experts, the LOAD list for layer L+1 is the union of the top-8 experts obtained by applying layer L+1's router to layer L's MoE input for each window token. A wrong guess costs idle bus time only.

**Moves.** Raw decode, HumanEval, peak.

- Caminus's trace on this card: of about 4 ms per token, 0.81 ms is per-stage cost and 1.09 ms is spent in one-task-wide stages with the bus idle (prior-art F1). The bus is idle for roughly 45% of the step.
- An idle window of 20 us at 960 GB/s is 19 MB, which fits the stores.
- If load-ahead recovers a third of the time above the byte bound: T=1 from 3.7 to 5.0 ms down to 3.4 to 4.3 ms (233 to 294 tok/s); a T=8 verify from 5.8 to 7.8 ms down to 5.5 to 6.8 ms. Hypothesis.

**Exactness.** Loads change no arithmetic. USE reads the true tile, from a cache or from memory. Rule 2 of the parent spec is untouched.

**Novelty: partly known.** Prefetching KV into GPU L2 with idle bandwidth ([arXiv 2504.06319](https://arxiv.org/pdf/2504.06319)), weights into on-chip cache during communication ([PRESERVE](https://arxiv.org/pdf/2501.08192)), next-layer expert prediction for CPU-to-GPU offload (Fate, HOBBIT, [Speculating Experts](https://arxiv.org/html/2603.19289v1), [MoE-CORE](https://arxiv.org/pdf/2610.01950)). New here: a task type inside one persistent kernel, run by workgroups that would otherwise spin, with LDS as a guaranteed store, for VRAM-resident weights.

**Experiment (selftest R12, no model).**

1. Read buffers of 4, 16, 64 and 128 MiB twice; record GB/s of the second read. This says which cache levels serve compute loads.
2. Synthetic tape alternating a narrow stage (20 us, no loads) and a wide stage (20 MB of loads), with and without LOAD tasks. Pass: at least 25% less wall time, identical checksums.
3. Offline, from reference traces (add the L+1 router applied at layer L to the R6 trace): recall of the predicted union. Kill the expert part below 80%.

**Effort and fit.** Medium. Lives in the tape scheduler of D1. Replaces D7 ("Infinity Cache: not a lever") only if step 1 shows the cache serves compute loads; the LDS form works regardless.

### N2. Round train with a host mailbox

**Mechanism.**

- Today a round is three launches and two host syncs, because drafted tokens must reach the host for PLE rows before verify (D1, D9).
- PLE enters at layer 1. Verify's embedding and layer 0 do not need it.
- So draft and verify run as one tape. After the draft stage the kernel writes the drafted ids and a sequence number to a mapped host page. A host thread gathers the PLE rows (8 tokens x 16 rows x 72 B, about 9 KB), writes them to a mapped buffer and bumps the sequence. The layer-1 PLE stage waits on that number under the bounded-wait rule of D1; layer 0 runs meanwhile.
- In greedy mode acceptance is a compare of argmax ids with the draft, so accept, commit and the next draft are further stages on the same tape. Tokens are written to the mapped page for streaming. A launch carries one round by default and may carry several while it stays under R1b's 50 ms.
- In sampling mode the host returns its picks through the same mailbox; the RNG order is unchanged.

**Moves.** HumanEval, peak.

- Saves two launches and two syncs per round. Per the parent spec their cost on Windows is unknown until R1. At 0.1 ms each pair the saving is 0.2 ms (2% of a 9.2 ms round); at 0.4 ms it is 0.8 ms (9%).
- Removes the idle gaps that let the GPU drop its clock (prior-art F13).

**Exactness.** Same stages, same arithmetic, same acceptance rule. A mailbox timeout is an abort of a verify, retried once as D1 already defines.

**Novelty: partly known.** A CPU service answering requests from running GPU kernels through shared memory is the GPUfs design (Silberstein et al., ASPLOS 2013; cited from memory, not fetched). Using it to fuse speculative rounds, and the observation that layer 0 hides the host latency, are new.

**Experiment (R1b extension).** Synthetic tape with one mailbox stage per step and a 9 KB reply, 30 minutes, display on the XTX. Pass: zero stale or torn reads (checksums), p99 wait under 100 us, zero aborts.

**Effort and fit.** Medium. Needs R3a (mapped host memory). Makes R3b (pinning the 10.7 GiB PLE table) unnecessary. If R3a fails, D9 stands as written.

### N3. Sixteen-column rounds

**Mechanism.**

- On this card dense products in a window run on WMMA (section 1). A tile has 16 columns; a window of 8 uses half. Columns 9 to 16 cost no dense bytes and no dense tile time.
- Pricing rule for the selector (extends D4): nodes 9 to 16 cost only their expert reads, their expert products and the second draft. Windows are 8 or 16 wide, not in between.
- Filler at high confidence: run the drafter a second time with drafted token 7 as the anchor, positions set correctly, and the context cache as it stands (the seven tokens of block 1 are missing from it). That gives 15 nodes. Linear 16-wide verify and commit above 8 already exist for lookup bursts.
- Filler at low confidence: second-best siblings, which needs 16-node trees on the fast path. Later.

**Moves.** HumanEval.

- Let p8 be the share of rounds that accept all 8 (in the traces; not yet read) and E2 the tokens block 2 adds when block 1 is fully accepted. Tokens per round = 7.17 + p8 x E2.
- Cost: a second draft (about 1.2 ms), about 20 more experts per layer (0.95 GB, 1.0 to 1.1 ms), expert arithmetic for 7 more tokens. A 9.2 ms round becomes about 11.6 ms.
- With p8 = 0.7: E2 = 3 gives 9.3 tokens, 800 tok/s (+3%); E2 = 5 gives 10.7 tokens, 920 tok/s (+18%). Hypothesis on both inputs.
- The selector chains only when block 1's confidences are high, which bounds the loss.

**Exactness.** Any draft is verified exactly. Rule 2 already covers window 16.

**Novelty: partly known.** Wider candidate sets for block-diffusion drafters are published ([DFlash](https://arxiv.org/abs/2602.06036v1), [DFlare](https://arxiv.org/html/2606.02091v1), [D2SD](https://arxiv.org/html/2606.04446)). Chaining a second block without target features, and pricing the extra nodes from tile fill, were not found.

**Experiment (no AMD card needed).** On the CUDA engine or the AMD reference path, draft block 2 as described on HumanEval-164 and log its accepted length when block 1 is fully accepted. Kill below a mean of 2.5. R5 already times WMMA with 8 and 16 live columns.

**Effort and fit.** Medium. Only pays if R5 puts window dense products on WMMA; with dot kernels 16 columns cost twice the arithmetic and N3 is dropped.

### N4. Split-nibble IU4 tiles for linear 4-bit operands

**Mechanism.**

- An int8 activation x is exactly 16 xh + xl with xh signed and xl unsigned, both 4-bit. Eight tokens become 16 columns: a full IU4 tile at twice the IU8 rate, against a half-empty IU8 tile.
- It applies only where the other operand is linear 4-bit in one plane: Q4_0 and Q4_K weights (the drafter file is `dflash2_q4`; any Q4_K dense tensor in the track, which the builder lists from the tensor table), and 4-bit KV (8 query heads per KV head x 2 nibbles = 16 columns).
- It does not apply to IQ3_XXS (section 2) or to 5-bit and 6-bit K-quants (two weight planes: a tie).

**Moves.** HumanEval, a little prefill at long context.

- Draft: about 3.4 G MAC per block (5 layers x 8 positions plus a 98,304-row head for 7 positions). At twice the tile rate the draft saves up to about 0.3 ms per round (3%). The draft need not even be exact.
- QSA attention at 4-bit KV: 168 M MAC per token (6% of a token's arithmetic); halved.
- Operands take 2 VGPRs instead of 4 (IU8) or 8 (FP16), which helps the 96-VGPR limit of the persistent kernel.

**Exactness.** Integer products are exact in any grouping. The per-block integer sum equals the dot-product kernel's, so T=1 on dot products and windows on IU4 stay bit-identical under rule 2, provided both combine blocks in the same FP32 order.

**Novelty: partly known.** Digit decomposition for exact integer products on low-precision matrix units ([AWE](https://arxiv.org/pdf/2609.24519), [MSD](https://arxiv.org/html/2601.16536v1)); llama.cpp notes that IU4 fits linear 4-bit formats (prior-art section 4). New: using the split to fill the tile at small windows.

**Experiment (R5 extension).** IU4 with nibble columns for 8 tokens against IU8 with 8 live columns, on Q4_0 data. Pass: bit-equal to a scalar result and at least 1.6x faster.

**Effort and fit.** Medium. Supersedes the "IU4 WMMA: not pursued" line for these operands only.

### N5. Dead-output elision in prefill

**Mechanism.** Layer 39 is a QSA layer. For every prompt token except the last, nothing reads its attention output or its MoE output: they feed only the lm_head, which prefill runs for the last token alone. For those tokens layer 39 computes its K and V projections and its indexer keys, and nothing else. The drafter taps end at layer 36 and are unaffected.

**Moves.** Prefill.

- Skipped per token: QSA q and o projections (25.2 M), eight experts (25.2 M), shared expert (3.1 M), router (0.5 M), the attention write-back and the whole MoE hyper-connection (6.3 M): 60.3 M of 2,770 M MAC, 2.2%.
- Also skipped: one tenth of all QSA attention and of all indexer scoring. At 1M that scoring is itself 134 M MAC per token per layer.
- Together about 2.5% to 3% at 2K. Derived.

**Exactness.** Every persistent buffer is bit-identical with and without it. The last token runs in full.

**Novelty: new for the exact case.** Skipping late layers for prompt tokens is published only as an approximation or a trained change ([SwiftKV](https://arxiv.org/html/2410.03960v3), [POP](https://arxiv.org/html/2602.03295), [RidgeFill](https://arxiv.org/pdf/2611.09709)). The search found no exact last-layer form in llama.cpp or vLLM.

**Experiment.** Snapshot hashes after a 2K prefill with and without elision must be equal; first-token logits equal. Runs on the reference path.

**Effort and fit.** Small. A flag on the last layer's stages in the prefill tape.

### N6. Prefill experts on IU4 with 4-bit activations (Gate B)

**Mechanism.**

- Prefill already uses its own arithmetic in the CUDA engine (`forward_target_body`: FP16 BLAS above 64 tokens), and Gate A compares decode modes after the same prefill. A prefill-only number format is therefore a Gate B matter, not a Gate A one.
- Weights: the m plane of section 2, decoded from grid index and sign, with the +4 term added from one per-block activation sum. The 62 level is read as 60: a 3% error on the rarest magnitude. Its share in real weights is counted offline; the error is far below IQ3_XXS's own.
- Activations: signed 4-bit with one scale per 16 elements, matching the tile depth.
- One IU4 tile product at 1,024 ops per clock per CU.

**Moves.** Prefill.

- Experts and the shared expert are 1.133 G of 2.708 G MAC after N5. At half cost the product demand falls by 21%, a factor of 1.265 on prefill if products bound it.

**Quality risk: high.** The in-house precedent is the Blackwell engine's `--pf-moe-w4a4`: HumanEval 149 to 145 and 152 to 148, GSM8K +1 (`benchmarks/rtx5090_prefill_w23/SUMMARY.md`). The floor is 148 with no margin. This must not carry the prefill claim unless Gate B passes at 148 with it on, and the speed and quality runs must use the same setting.

**Novelty: partly known.** W4A4 serving ([COMET](https://arxiv.org/pdf/2410.12168)) and the in-house path above. The exact structure of the IQ3_XXS alphabet and the m-plane map are new.

**Experiment.** A reference-path flag that rounds expert input activations to 4 bits in prefill only (existing kernels, low nibble zeroed after rounding). HumanEval-164 and the logit-agreement compare of 10.2. Kill below 148.

**Effort and fit.** Experiment small; kernel medium. Independent of D5 and D6.

### N7. Bit-plane lm_head

**Mechanism.**

- The Q6_K head is repacked at load into a high plane (top 4 bits of each 6-bit value, with the scales) and a low plane (2 bits). The split is lossless.
- Pass 1 reads only the high plane and computes, per row, the exact integer block sums of the high part. The low part of a block lies in an integer interval that depends only on the activation (3 x the sum of its positive entries, 3 x the sum of its negative ones), so each row gets a rigorous upper bound.
- Pass 2 finishes, in the unchanged arithmetic and order, only rows whose bound reaches the best finished score. Ties go to the lowest id as before.
- The draft head (0.27 GiB) can become a view of the high plane for its 98,304 ids.

**Moves.** Raw decode slightly; VRAM at 1M.

- The low plane is about 30% of the head's 0.42 GB. If nearly all rows are pruned: 0.13 GB less per token (5% of 2.43 GB) and per round (3%). Arithmetic is unchanged.
- 0.27 GiB of VRAM if the draft head is shared.
- Sampling needs the top 64, so the threshold is the 64th score and fewer rows are pruned; fall back to the full head above 25% survivors.

**Exactness.** Survivors are computed exactly as today; a pruned row is provably below the winner. The bound is evaluated in integers per block and combined with outward rounding.

**Novelty: partly known.** Exact inner-product pruning ([To Index or Not to Index](https://arxiv.org/pdf/1706.01449)), approximate screening ([L2S](https://arxiv.org/pdf/1810.12406)), index heads ([arXiv 2608.27460](https://arxiv.org/pdf/2608.27460)), tile-fused exact argmax ([arXiv 2603.15854](https://arxiv.org/pdf/2603.15854)). A bit-plane split of a K-quant head with an integer interval bound was not found.

**Experiment (host only).** numpy on the head tensor and final hidden states from a reference trace: survivor share for top-1 and top-64. Kill above 10% for top-1. The same script measures the cluster-bound claim of section 2.

**Effort and fit.** Medium for a small gain. Replaces "exact lm_head shortlists: not pursued" only if the experiment passes.

### N8. Threshold-carry top-512

**Mechanism.**

- The fast path's rule is the exact top 512 groups by score, ties to the lowest index (L1).
- While scoring, keep every group whose score is at least t0, where t0 is the previous token's 512th score for that layer minus a margin. If at least 512 are kept, select exactly among them (a few thousand). If fewer, repeat with no threshold.
- The result is the same pure function of the scores whatever t0 was, so it stays batch-invariant.

**Moves.** Round time at 256K and beyond; needed for 1M to be usable.

- It turns selection into a compaction inside the scoring pass and removes ten one-workgroup-wide stages and the score matrix (16.8 MiB at 1M).
- The parent spec prices the difference between a wide and a narrow indexer at 0.6 to 1.0 ms per round at 256K to 512K.

**Exactness.** Selection is exact by construction; the count check guards the threshold.

**Novelty: partly known.** Sub-range maxima for GPU top-k ([Dr. Top-k](https://arxiv.org/pdf/2109.08219)); threshold reuse is standard in retrieval. L1 left the pass count to the builder; this is one answer.

**Experiment (R11 extension).** Drifting synthetic queries, then real key dumps: selections identical to the scalar rule; second-pass rate under 5%.

**Effort and fit.** Small to medium, inside L1.

### 1M context: memory, derived

- The 4090 log shows 16.63 GiB at 16K with BF16 KV, so about 16.3 GiB fixed in the CUDA layout: experts 11.28, dense 3.01 (expanded to int8 at load), drafter 0.43, state and scratch the rest.
- 1,048,576 tokens x (5,760 + 330) B = 5.95 GiB. Total 22.3 GiB against 21.5 to 22.5 GiB usable. The CUDA layout does not fit reliably.
- The fast path stores dense tensors at their file width, about 1.9 GiB instead of 3.01, and can share the draft head (N7): about 20.9 GiB. Fits with 0.6 to 1.6 GiB spare.
- Consequence: the translated reference path cannot run 1M on this card. At 1M Gate A is fast path against fast path, plus the needle test; reference replay stops at the largest context the reference fits.

## 4. Considered and killed

| Idea | Why it fails |
|---|---|
| Exact IU4 for IQ3_XXS | Two weight planes x two activation nibbles; never faster than IU8 (section 2) |
| Cluster or subspace bounds for the lm_head | Bounds three to nine times too loose in 2,048 dimensions (section 2) |
| Target router run early for drafted tokens | Router input is the layer's own hidden state |
| Codebook lookup tables for IQ3_XXS products | Per-element signs give 4,096 entries per 4-weight group per token; building them costs more than the products, and lookups are gathers |
| Skipping zero SwiGLU outputs in `down` | Row-major blocks interleave the bytes; a zero needs four adjacent zeros to skip anything; few values quantise to exactly zero |
| Lossless entropy coding of dense weights | Saves about 0.35 GB per token; decoding costs about 1.2 ms |
| Bound-pruned indexer scoring | Same looseness as the lm_head bounds: slack near twice the selection threshold |
| Starting the next draft during verify | The bus is the limit; the anchor is unknown until the head finishes |
| CPU help for ragged expert tiles in prefill | At most about 7% of the needed arithmetic, and a non-goal |

## 5. Ranking by expected gain per effort

| # | Technique | Gain | Effort | Exact |
|---|---|---|---|---|
| 1 | N5 dead-output elision | prefill +2.5% to 3% | small | yes |
| 2 | N1 load-ahead tape | decode and rounds, 10% to 20% | medium | yes |
| 3 | N2 round train | 2% to 9% per round, set by R1 | medium | yes |
| 4 | N8 threshold-carry top-512 | 0.6 to 1.0 ms per round from 256K | small to medium | yes |
| 5 | N3 sixteen-column rounds | HumanEval +3% to +18% | medium | yes |
| 6 | N6 IU4 experts, 4-bit activations | prefill x1.26 | medium | no, Gate B, high risk |
| 7 | N4 split-nibble tiles | about 3% per round; QSA arithmetic halved at 4-bit KV | medium | yes |
| 8 | N7 bit-plane head | raw decode up to +5%; 0.27 GiB | medium | yes |

## 6. Path to the floor

Base means the parent spec's design at its stated band (verify at 1.2x to 1.6x of byte time at 858 GB/s). Assumed where not measured: draft 1.2 ms, commit 0.4 ms, launches and syncs 0.2 to 0.8 ms per round, 15% of prefill time outside matrix products. All rows Derived from Hypotheses.

| Floor | Combination | Arithmetic | Result |
|---|---|---|---|
| HumanEval 780 | Base | verify 4.86 ms of bytes x 1.2 to 1.6 = 5.8 to 7.8; round 7.6 to 10.2 ms; 7.174 tokens | 703 to 944 |
| | + N2 | host cost to 0.05 ms: 7.45 to 9.45 ms | 759 to 963 |
| | + N1 | a third of the time above bytes recovered: verify 5.5 to 6.8; round 7.1 to 8.5 ms | 846 to 1,005 |
| | + N3, if its test passes | +3% to +18% | 870 to 1,180 |
| Raw 178 | Base (D1) | 2.83 ms at 57% to 77% of bound: 3.7 to 5.0 ms | 201 to 272 |
| Peak 1,230 | Base + N2 | T=32 and T=64 byte times 8.7 and 10.8 ms against the 4090's 13.55 and 20.31; needs 10.5 T MAC/s with 3.5 tokens per expert | reached only if R5 shows that rate |
| Prefill 12,069 | Base + N5, exact | 0.85 x u x (56.5 to 61.4 T MAC/s) / 2.708 G: 17,700 to 19,300 x u | 5,700 to 6,200 at u = 32%; 8,000 to 8,700 at 45%; floor needs u = 63% to 68% |
| | + N6 | demand / 1.265: 22,400 to 24,400 x u | 10,100 to 11,000 at 45%; floor needs u = 49% to 54% |
| 1M context | Fast-path layout + N8 (+ N7) | 20.9 GiB of 21.5 to 22.5 | fits |
| 148 of 164 | none | set by the weights; the parent spec allows the fast path 2 problems of drift | not movable by speed work; N6 lowers it |
| Gate A | all of the above | N1 to N5, N7, N8 change no arithmetic or keep rule 2; N6 is prefill only | holds |

## 7. What stays out of reach

- **Prefill 12,069, exact.** It needs 63% to 68% of the card's matrix peak, sustained, with weights streamed. The best published figure on this card is about 32%. Expect 8,000 to 8,700 at an already ambitious 45%. With N6 the floor sits at 49% to 54% utilisation, and N6's precedent costs 4 HumanEval problems, which the 148 floor does not allow.
- **Peak 1,230: at risk, not ruled out.** Bytes allow it. It depends on 10.5 T MAC/s in bursts where each expert serves about 3.5 tokens, which no kernel on this card has shown. R5 settles it.
- **148 of 164.** The 4090 scored exactly 148. Accumulation-order drift alone can move the fast path by a problem or two either way.
- HumanEval 780 and raw 178 are reachable on paper, 780 only with the persistent kernel at the good end of its band or with N1.

## 8. New checks for the home script

| Check | Covers | Needs a model |
|---|---|---|
| R12 second-touch read rates; synthetic load-ahead tape | N1 | no |
| R1b with a mailbox stage | N2 | no |
| R5 with nibble columns on Q4_0 data | N4 | no |
| R11 with threshold carry | N8 | no |
| Host test: every `iq3xxs_grid` byte is in {4, 12, ..., 52, 62} | section 2, N6 | no |
| Snapshot-hash equality with and without elision | N5 | yes, reference path |
| Block-2 acceptance on HumanEval-164 | N3 | yes, any card |
| Head survivor share and cluster-bound check, numpy | N7, seed 2 | head tensor and a trace |
| Next-layer router recall from traces | N1 | yes, reference path |
| 4-bit expert activations in prefill, HumanEval and agreement | N6 | yes, reference path |

## Sources

Found by web search on 2026-12-15; summaries only.

- Fate, cross-layer gate prediction: https://arxiv.org/pdf/2502.12224v1
- HOBBIT: https://arxiv.org/pdf/2411.01433
- Speculating Experts: https://arxiv.org/html/2603.19289v1
- MoE-CORE: https://arxiv.org/pdf/2610.01950
- PreScope: https://arxiv.org/html/2509.23638v1
- Asynchronous KV cache prefetching into L2: https://arxiv.org/pdf/2504.06319
- PRESERVE: https://arxiv.org/pdf/2501.08192
- DFlash: https://arxiv.org/abs/2602.06036v1
- DFlare: https://arxiv.org/html/2606.02091v1
- D2SD: https://arxiv.org/html/2606.04446
- PipeSpec: https://arxiv.org/html/2505.01572v1
- AMUSD: https://arxiv.org/abs/2410.17375
- AWE, exact integer products on FP4 units: https://arxiv.org/pdf/2609.24519
- MSD, activation decomposition: https://arxiv.org/html/2601.16536v1
- COMET, W4A4KV4: https://arxiv.org/pdf/2410.12168
- LiquidGEMM, W4A8: https://arxiv.org/pdf/2509.01229
- SwiftKV: https://arxiv.org/html/2410.03960v3
- POP, prefill-only pruning: https://arxiv.org/html/2602.03295
- RidgeFill: https://arxiv.org/pdf/2611.09709
- To Index or Not to Index, exact MIPS: https://arxiv.org/pdf/1706.01449
- Learning to Screen (L2S): https://arxiv.org/pdf/1810.12406
- Vector-index output embeddings: https://arxiv.org/pdf/2608.27460
- Tile-fused exact argmax sampling: https://arxiv.org/pdf/2603.15854
- Dr. Top-k: https://arxiv.org/pdf/2109.08219
- GPUOpen, WMMA on RDNA 3: https://gpuopen.com/learn/wmma_on_rdna3/
- GPUfs (Silberstein et al., ASPLOS 2013): cited from memory, not fetched.
- In-repo: `benchmarks/multi_gpu/rtx4090/`, `benchmarks/rtx5090_prefill_w23/SUMMARY.md`, `csrc/ggml_iq_tables.cuh`, `csrc/engine_iq.cu`, `docs/superpowers/research/2026-12-14-gfx1100-prior-art.md`.
