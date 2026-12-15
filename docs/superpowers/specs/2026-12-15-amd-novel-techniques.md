# Techniques toward the RTX 4090 floor on the RX 7900 XTX

Date: 2026-12-15, revision 3. Status: design proposal, no product code. Parent: `2026-12-14-amd-7900xtx-port-design.md` (section 2 goal 0 is the floor). Audience: the engineer who plans the port and the reviewer.

Revision 2 merges four sources into one ranked list:

- Fable's revision 1 of this file (N1 to N8).
- Neon's review of it: `../research/2026-12-15-neon-review-of-novel-techniques.md`.
- Neon's own list, T1 to T12, written without repo access: `../research/2026-12-15-neon-novel-techniques.md`.
- The SoloSpec notes: `../research/2026-12-15-solospec-notes.md`.

Revision 3 adds six outside lists, each saved with the coordinator's triage:

- DeepSeek, two rounds: `../research/2026-12-15-deepseek-novel-techniques.md`.
- ChatGPT: `../research/2026-12-15-chatgpt-novel-techniques.md`.
- GLM 5.3: `../research/2026-12-15-glm-novel-techniques.md`.
- Qwen 3.8 Max: `../research/2026-12-15-qwen-novel-techniques.md`.
- Grok: `../research/2026-12-15-grok-novel-techniques.md`. Nothing survives.
- Mythos 5.2: `../research/2026-12-15-mythos-novel-techniques.md`. The strongest list.

Every survivor was checked again here against the code and section 1. Section 1.4 holds the new facts. Section 3 has a new rank order and five new entries (16 to 20). Section 3A is new: design rules for the fast-path kernels. Section 6 has the day-one tests that decide exact prefill. Section 7 has collectors C19 to C30.

Technique numbers are ids. They are the same as in revision 2, so "technique 7" still means threshold carry. Rank is a separate column.

Labels on every number:

- **Measured**: a saved log in this repo (NVIDIA), or another project's own measurement on this card (prior-art survey).
- **Derived**: arithmetic from code, model dimensions or measured numbers.
- **Assumed**: not checked anywhere yet.

Nothing here is a measurement of this engine on AMD. This PC has no AMD GPU. Web sources of revision 1 were read as search summaries only.

Owner's rules, unchanged: the floor table; Gate A token-exact; Gate B quality; gfx1100 only; no hand-written assembly for now (builtins are fine); no driver or registry change, ever. No kernel runs over 250 ms. New AMD kernels are `k_amd_*` with zero scratch.

## 1. Facts checked for this revision

### 1.1 Model shape

| Fact | Value | Status | Neon's assumption |
|---|---|---|---|
| Layer pattern | 40 layers; QSA where `l % 4 == 3` (10), GDN elsewhere (30) | Measured in code (`model_format_iq.hpp:112-132`) | Right |
| HC streams | 4 streams of 2,048 (`HC_DIM` 8192), low rank 256 | Code (`:114-116`) | Right |
| Where PLE is consumed | Layer index 1, the second layer, before its attention hyper-connection (`engine_iq.cu:2745`) | Code | Wrong. Neon has "layer 2, so layers 0 and 1 hide the host work". Only layer 0 does: half the shadow |
| PLE row use | 16 rows of 128 values per token, concatenated to 2,048 (`k_ple_lookup_iq`, output `[B, 2048]`); 72 B per IQ4_NL row | Code | Wrong. Neon sums the 16 rows to 128 values on the CPU. A host reduction would send 4,096 B per token, not fewer than the 1,152 B of raw rows |
| QSA | 16 query heads, 2 KV heads, head dim 256; 512 groups of 4 tokens; indexer 4 heads of 128 | Code (`:133-141`) | Right |
| GDN | 16 key heads, 32 value heads, head dim 128; state 32 x 128 x 128 FP32 = 2 MiB per layer, 60 MiB in all | Code (`:123-128`) | Wrong in T6 (30 MiB) |
| GDN state in verify | Read once per step, rows kept in registers for all window tokens, not written (`k_gdn_recurrence_iq`, grid 32 x 16) | Code (`engine_iq.cu:2845-2854`) | Wrong in T9: no per-node state copies exist, so the "240 to 720 MiB" of tree traffic is not there to save |
| KV bytes per token, 10 layers | INT4 5,760; INT8 10,880; BF16 20,480; indexer keys 330 | Derived from the allocations (`engine_iq.cu:2094-2116`) | Right (5.625 GiB + about 0.32 GiB at 1M) |
| KV layout | One K and one V buffer per QSA layer; 256 MiB each at 1M INT4; offsets are `size_t` (`kernels_iq_sm86.cuh:2298`, `:2464`) | Code | Wrong: Neon assumes one arena |
| Experts, IQ3_XXS track | 11.28 GiB for 10,240 experts; 1.183 MB each; 47.3 MB per distinct expert across 40 layers | Measured (`benchmarks/multi_gpu/rtx4090/full_run.log:340`), then derived | Not stated |
| Dense, CUDA layout, IQ3_XXS track | 0.20 GiB raw + 1.86 GiB packed = 2.06 GiB (2.21 GB) | Measured (`rtx5070ti`, `rtx4070sti` logs). The 4090 log shows 1.15 GiB raw because the 0.95 GiB embedding sits in VRAM there | Close (1.88 GB) |
| Dense at file width, IQ3_XXS track | 2.03 GB | Assumed. It is Strata's count for the UD-IQ4_XS file | |
| GGUF types | UD-IQ4_XS file: `token_embd` Q5_K, `output_hc_*` Q8_0, PLE conv F16 (measured, `pack_ud_iq4xs.log`); lm_head Q6_K (derived: 417 MB = 248,320 x 2,048 x 210/256 B); router F32 (Strata's statement) | Mixed | Asked for it |
| GGUF types, IQ3_XXS track | Not in the repo | **Not verified** | |
| Drafter | 5 layers, taps at layers 20 to 36, block of 8 (anchor + 7), 16 candidates per position, 8-node tree | Code (`:157-169`, `TreeSpecIQ`) | Wrong: Neon assumes 24-node trees touching 115 to 136 experts per layer |
| Draft head on the 4090 floor run | Full vocabulary, Q4_0, 0.27 GiB (`df_vocab=248320`); the engine default and the parent spec's D8 are 98,304 ids, 0.105 GiB | Measured (log), derived | Right in the review (0.105 GiB) |
| HumanEval acceptance | 7.174 tokens per round of a possible 8; 779.9 tok/s; 148/164 | Measured (`iq_humaneval.txt:4`), official model | Wrong: Neon uses 4.93, so its 6.32 ms step target is wrong. The real target is 9.20 ms per round |
| 4090 step times | T=1 5.10 ms; verify T=8/16/32/64/128 7.27/10.50/13.55/20.31/33.85 ms; draft 1.02; commit 0.35 | Measured (`full_run.log:343-351`) | |
| Peak | 1,230.2 tok/s at 23.8 tokens per round: 19.35 ms per round | Measured (`iq_large_edit_hybrid.txt`) | |
| Prefill | 2,048 tokens in 0.170 s | Measured | Right |
| `iq3xxs_grid` | Magnitudes {4, 12, 20, 28, 36, 44, 52, 62}. 62 fills 84 of the 1,024 grid bytes (8.2%) | Counted from `ggml_iq_tables_host.hpp` | T1 treats 62 as 60 |
| VRAM at 1M, CUDA layout | 21.41 GiB on the RTX 3090, IQ3_XXS, INT4 KV, older build | Measured (`docs/BENCHMARKS.md:262`) | Not known to Neon |

### 1.2 Hardware

| Fact | Value | Status |
|---|---|---|
| LDS | 48 WGPs x 128 KiB = 6 MiB. At 192 resident workgroups each gets at most 32 KiB | Checked by the coordinator |
| WMMA rate | 512 ops per clock per CU for FP16, BF16, IU8; 1,024 for IU4 | Measured by GPUOpen |
| IU4 and IU8 sign flag | One flag per operand, for the whole tile (`_iu4_w32(sa, a, sb, b, c, clamp)`) | Builtin signature, prior-art F6 |
| Clock under compute load | 2.3 to 2.5 GHz | Assumed |
| L2 6 MiB; GL1 256 KB per shader array; 12 shader arrays | Neon's figures | Assumed |
| Whether compute loads are served from the Infinity Cache | Unknown | R12 part 1 measures it |
| `__builtin_nontemporal_load` cache policy on gfx1100; `s_setprio` and `s_getreg` as builtins; IU4 nibble order | Unknown | Section 7 |
| Usable VRAM with the display on the card | 21.5 to 22.5 GiB | Assumed (parent 9.2) |

### 1.3 Corrections to revision 1

| Revision 1 said | Correct | Raised by |
|---|---|---|
| 12 MiB of LDS (192 x 64 KiB) | 6 MiB; 32 KiB per workgroup | Neon |
| N3 adds about 20 experts per layer, 0.95 GB, round 11.6 ms | 38.3 to 64.7 experts: +26.4, 1.25 GB, 1.45 ms. Round 12.1 to 13.2 ms | Neon |
| N3 kill below E2 = 2.5 | Break-even is E2 of 3.6 to 4.5. The old rule would approve a slowdown | Neon |
| N4 puts a signed high nibble and an unsigned low nibble in one tile | Impossible: one sign flag per operand. Both nibbles unsigned, with a bias and a correction (already in the collectors plan, Task 25) | Neon |
| N4 saves 3% per round on the draft | The draft carries 11.7 MAC per byte against a ridge of 71.6: bytes bound it. About 1% | Neon |
| N6 numerator 1.133 G MAC, gain 1.26x | 1.10 G after N5. Realistic 1.10x to 1.20x | Neon, partly |
| N6: 62 is the rarest magnitude | It is 8.2% of grid bytes; 52 is rarer | This revision |
| N7 frees 0.27 GiB | 0.105 GiB with the 98,304-id head | Neon |
| N8 score matrix 16.8 MiB | 16.0 MiB | Neon |
| T=1 reads 2.43 GB | 2.56 to 2.74 GB: the GDN state round trip (0.13 GB) was missing, and dense is 2.03 to 2.21 GB | Neon, partly (2.66) |
| Dense is 3.01 GiB in the CUDA layout, "expanded to int8" | 2.06 GiB. The other 0.95 GiB is the embedding | This revision |
| The reference path cannot run 1M | It can, with the embedding in mapped host memory (section 5) | This revision |

Where Neon is wrong, besides the table in 1.1:

- **T1 Mode A is not exact and cannot be made exact for free.** The 62 correction touches about one grid byte in twelve. It needs two more IU4 products, which makes four against one IU8 product. Revision 1's verdict stands.
- **T1's gain is against an FP16 dequantise path.** Two IU4 products at twice the rate tie one IU8 product.
- **The 32-bit overflow at 372K or 745K tokens** does not exist in this layout. The rule is kept anyway (section 5).
- **T10's 150 ms launches** would hold the display for nine frames unless the driver preempts mid-kernel. Not known; section 4.
- **N6 at 1.05x** assumes one scale per 16 activations. One per 32 matches the integer block and costs no extra epilogue.
- **Neon's decode verdicts** (raw 240 to 300, peak 1,400 to 1,950, HumanEval 760 to 860) rest on the wrong acceptance and tree size. They are not used.

### 1.4 Facts checked for revision 3

| Fact | Value | Where |
|---|---|---|
| Do indexer scores bias attention? | No. They only select. The attention kernel takes the group list and never the scores | `csrc/kernels_iq_w4.cuh:2019` (the `topk_grp` argument), `:2040-2042`, `:2076-2082` |
| Selection with 512 or fewer complete groups | The top-k kernel writes groups 0 to n-1 and returns. It does not read the scores | `csrc/kernels_iq_sm86.cuh:2105-2108` |
| Indexer bypass at short context | Already in the reference. Up to position 2,051 the engine runs its dense graphs: no score kernel, no top-k kernel | `csrc/engine_iq.cu:3722`, `:3845`, `:4061`, `:4090`, `:4115`, `:4144`, `:4491`; the skipped calls are inside `if (use_sparse)` at `:2896` |
| What still runs at short context | The indexer projection and the key store. Later tokens need the keys | `csrc/engine_iq.cu:2877`, `:2880-2892` |
| Dense and sparse at the boundary | Same positions, same order, same split, so the same bits. With all groups listed the item list is 0 to len-1 | `csrc/kernels_iq_w4.cuh:2037-2043`, `:2076-2082` |
| The reference top-512 rule | Not a plain top-512. Scores go into 255 bins scaled by the largest score. Bins above the threshold bin are taken whole. The threshold bin is filled in index order. Scores of zero or less are taken last | `csrc/kernels_iq_sm86.cuh:2123-2190` |
| The collectors plan's host rule | `topk512_exact` is a plain top-512 with ties to the lower index. It can pick other groups than the reference | `csrc/amd/arith_host.hpp:167-178` on branch `amd/p1b` |
| IQ3_XXS operands in the reference | Already integers. Grid bytes with signs go into the integer product. The scale `d x (0.5 + s) x 0.5` is applied after the sum of each 32 weights, with the activation's own scale for that token and block | `csrc/ggml_iq_common.cuh:509-530`; `csrc/kernels_iq_w4.cuh:4703-4731` |
| IQ3_XXS layout | An 8-bit index into a 256-entry table of four magnitudes. Signs are 7 bits per 8 weights. 98 B per 256 weights: 3.0625 bits per weight | `csrc/ggml_iq_common.cuh:503-516` |
| Load-time repack | The reference repacks IQ3_XXS into tensor-core tile order at load, with zero extra bytes | `csrc/kernels_iq_w4.cuh:66-76`, `:203` |
| Routed activations | Already gathered through a token list. No expert-contiguous copy exists | `csrc/kernels_iq_sm86.cuh:1095-1140`; `csrc/kernels_iq_w4.cuh:1413`, `:1697`, `:1975`, `:3220` |
| GDN commit arithmetic | The same decay, dot, and update as the recurrence, in the same order. It reads and writes 60 MiB | `csrc/kernels_iq_w4.cuh:4530-4612` against `csrc/kernels_iq_sm86.cuh:3106-3122` |
| What the drafter reads | The anchor id, the embedding, the taps of layers 20 to 36 and its own KV. Nothing the target commit writes | `csrc/engine_iq.cu:3444-3460`; `csrc/model_format_iq.hpp:160` |
| Commit overlap today | The reference already runs the drafter-context commit beside the GDN commit | `csrc/engine_iq.cu:3880-3890` |
| The next anchor | The last id the host walk emits: the target's bonus token. It exists only after the lm_head | `csrc/engine_iq.cu:4187-4213`, uploaded at `:4078` |
| Drafter head share | The 98,304-id head is 0.105 GiB, 39% of the 0.29 GB a draft reads | Derived from 1.1 |
| R5 already times register-only FP16 WMMA | `tflops_wmma_f16_reg_c16` | `csrc/amd/selftest_amd.cpp:932-935` |
| Mythos's LLVM reading (`v_dot2acc_f32_f16` is a VOPD component; `__builtin_amdgcn_fdot2` needs dot10-insts; gfx1100 has it) | Not checked again here. No LLVM source on this PC | C19's compile probe decides |

Three of these change the triage:

- **The indexer bypass (Mythos x1) is not a gain.** The 4090 floor run already has it. The fast path must keep it (rule K8).
- **Integer operands, the token-list gather and the load-time repack are the reference's own form.** Mythos #1, ChatGPT #3 and Qwen #1 are rules to keep, not gains over the 4090.
- **The top-512 rule to match is the bin rule.** Technique 7 and technique 18 must give the reference's selection, or the fast path picks other groups than the reference above 2,051 positions. Section 8.

## 2. The floor in this card's units

Bytes use 858 GB/s (Caminus, sustained on this card, measured). U is distinct experts per layer in a window: two thirds of independent routing (assumed; R6 measures it).

| Floor | What it asks | Status |
|---|---|---|
| HumanEval 780 | A round in 9.20 ms at 7.174 tokens. Bytes at U = 38.3: dense 2.03 to 2.21 + drafter 0.29 + state 0.25 + experts 1.81 = 4.38 to 4.56 GB, 5.1 to 5.3 ms. The round must run within 1.73x to 1.80x of its byte time | Derived |
| Raw 178 | 5.62 ms per token against 2.56 to 2.74 GB (2.98 to 3.19 ms): 53% to 57% of the byte bound. Caminus reaches 57% to 77% | Derived |
| Peak 1,230 | Bursts of 32 and 64 no slower than 13.55 and 20.31 ms. Bytes at U = 109 and 148: 7.5 and 9.4 GB, 8.7 and 11.0 ms. Arithmetic: 210 G MAC for T=64 in 20 ms is 10.5 T MAC/s, with 3.5 tokens per active expert | Derived |
| Prefill 12,069 | 2,048 x 2.77 G MAC in 0.170 s: 33.4 T MAC/s. The card's WMMA peak is 56.5 to 61.4 T MAC/s. That is 54% to 59% of peak for products alone | Derived; clock assumed |
| 1M context | 5.95 GiB of INT4 KV and indexer keys beside the weights | Derived |
| 148/164 | The 4090 scored exactly 148 on the official model. Zero margin | Measured |

Two facts still shape everything:

1. **Arithmetic, not only bytes, decides the decode floors.** A T=8 verify is 26.2 G MAC. The one multi-column dot kernel measured on this card family ran at about 1 T MAC/s (Caminus, prior-art F2). Window dense products need WMMA.
2. **Stage count decides whether bytes are reached.** Caminus pays 3 to 5 us per weight stage beyond its bytes and 1.09 ms per token in one-task-wide stages (measured, Linux). Technique 1 is about this.

## 3. The ranked list

Ranked by expected gain per effort against the floor. "Exact" means Gate A is untouched and no Gate B run is needed beyond the fast path's own.

| Rank | Id | Technique | Sources merged | Floor metric | Expected gain | Effort | Exact |
|---|---|---|---|---|---|---|---|
| 1 | 1 | Fused wide stages, with publish-once handoff | T3, prior-art F4, Mythos #3, DeepSeek #5, #9, #12 and round 2 #4, Grok #7 | HumanEval, raw, peak, prefill | decides 690 to 750 or 825 to 910 on HumanEval | M | yes |
| 2 | 2 | Dead-output elision in prefill | N5 | prefill | +2.5% to 3% | S | yes |
| 3 | 3 | Round train with a host mailbox | N2, T7, T10, Qwen #6, DeepSeek round 2 #7 | HumanEval, peak | 2% to 9% per round | M | yes |
| 4 | 16 | Few-column dot2acc kernel | Mythos #2, DeepSeek #11 | peak, HumanEval | decides peak; up to 5% per round | M | yes |
| 5 | 4 | Load-ahead tape | N1 | HumanEval, raw | 3% to 8% | M | yes |
| 6 | 5 | Union-priced window and tree | D4, T8, N3's pricing, DeepSeek round 2 #2 | HumanEval | 1% to 3%; more on chat | S | yes |
| 7 | 6 | Grouped MoE with fixed-slot sums | T5, P1, ChatGPT #2 and #3, DeepSeek #4 and round 2 #6 | prefill, verify | 2% to 7% prefill | M | yes |
| 8 | 7 | Threshold-carry top-512 | N8 | 1M usable | 1.2 to 2 ms per round at 1M | S to M | yes |
| 9 | 8 | Two workgroups per WGP with priority | T2 | prefill | unknown; Neon claims +15% | S | yes |
| 10 | 9 | Prediction carry through the suffix graft | SoloSpec 3.3 | HumanEval | +1% to 2% tokens | S | yes |
| 11 | 17 | Draft under the verify tail | GLM T4, Qwen #5 | HumanEval, chat | 0% to 3% on code; more on chat | M | yes |
| 12 | 10 | Nontemporal weight streams | T6 | raw, HumanEval | up to 1.4% to 4% | S | yes |
| 13 | 20 | Expert address phases | ChatGPT #4 | HumanEval, raw | 0, or up to 1 ms per round | S | yes |
| 14 | 18 | Certified indexer search | ChatGPT #1, GLM T2's indexer half | 1M usable | up to 0.3 ms per round at 1M | M | yes |
| 15 | 11 | Sixteen-column rounds | N3 | HumanEval | -7% to +7% | M | yes |
| 16 | 12 | Parent-aware re-ranking, the residual | SoloSpec LiteTree | HumanEval | 0 to +5% | M | yes |
| 17 | 19 | Shortlist draft head | Mythos #5 | HumanEval | under 1% net | S | yes |
| 18 | 13 | Nibble-split IU4 for linear 4-bit operands | N4, T1's split | HumanEval | about 1% | M | yes |
| 19 | 14 | Lossy prefill | N6, T1 Mode B, T12, GLM T6 | prefill | x1.10 to x1.20 each | M | no: Gate B |
| 20 | 15 | Tiered KV | T11, DeepSeek #13 | 1M | fallback only | M to L | tiering yes |

Not ranked, because they are rules and not options: integer-coded operands, compressed-operand GEMMs, lazy commit, the token-list gather, commit beside the drafter. Section 3A.

**Same idea, merged:**

- **N2, T7, T10** are one mechanism: a running kernel asks the host for data through shared memory. Kept: N2's form (one round per launch, layer 0 as cover). From T7: nothing new survives, since its row reduction is wrong and its overlap is N2's. From T10: launches longer than one round, but only up to a measured length.
- **N4, T1, N6** are one mechanism: 4-bit operands on IU4 tiles. Exact form for linear 4-bit operands: technique 13. Exact form for IQ3_XXS: dead. Lossy form (4-bit activations): technique 14.
- **T8, D4, N3's pricing rule** all price a window by its expert union: technique 5.
- **T3 and prior-art F4** are stage fusion: technique 1.
- **N1 and T6** compete for the same 96 MB cache. At most one of their cache forms ships; R12 picks.
- **T9** is what the reference recurrence already does, in a form that is not bit-exact. Killed.

Merged in revision 3:

- **Mythos #3, DeepSeek #5, #9, #12 and Grok #7** are stage fusion or its handoff: technique 1. New from Mythos: fresh addresses as the coherence rule (rule K7).
- **Mythos #2 and DeepSeek #11** are one kernel for experts with few tokens: technique 16.
- **GLM T4 and Qwen #5** are one idea, drafting while the verify tail runs: technique 17.
- **Mythos #4, ChatGPT #5 and GLM T5** are one commit design: rules K5 and K6.
- **Mythos #1 and #6, Qwen #1 and #2** are one operand design: rules K1 to K3.
- **ChatGPT #1 and the indexer half of GLM T2** are bound-pruned indexer scoring: technique 18. It pairs with technique 7.
- **GLM T2's lm_head half, Qwen #7, ChatGPT's lm_head certificate and N7** are one family. Parked, as before.
- **DeepSeek round 2 #2** is technique 5. **Qwen #6 and DeepSeek round 2 #7** are technique 3.

### 1. Fused wide stages

- **Mechanism.** Each tile's epilogue stays in registers: output product, the 4-stream HC update, RMSNorm, and quantisation for the next product. One LDS reduction per tile for the norm and the activation scale. Router, shared-expert gate and HC down reads share one stage. No one-task-wide stage is left on the tape.
- **Arithmetic.** The model has about 12 stages per layer, 480 per step. At 4 us each: 1.9 ms. Narrow stages: 1.1 ms. Unfused T=1: 3.0 to 3.2 + 1.9 + 1.1 = 6.0 to 6.2 ms, 162 to 167 tok/s, under the 178 floor. Fused to 6 stages per layer with narrow work folded in (0.3 ms): 4.3 to 4.5 ms, 223 to 234 tok/s. T=8 verify: 4.8 to 5.0 ms of bytes + 1.3 = 6.1 to 6.3 ms; round 7.9 to 8.7 ms; 825 to 910 tok/s. Unfused: round 9.6 to 10.4 ms, 690 to 750. Derived from Caminus's Linux stage costs.
- **Prefill.** HC, norm and quantise traffic is about 5.1 GB per 2K chunk (2,048 x 80 x 32 KB; derived): 6 ms of 170.
- **Gates.** Same FP32 operations in the same order. Gate A by rule 2 of the parent spec.
- **Prior art.** Caminus (idea only, AGPL), llama.cpp Vulkan fusions (#34187), hipEngine's GDN kernel, FlashAttention-3 and CUTLASS epilogues. Known. It ranks first because the floor fails without it.
- **Home check.** Synthetic tape with the same bytes cut into 480 and into 240 stages (section 7, C1). Keep the 6-stage plan when the stage cost is at most 5 us. Above 8 us the decode floors are restated.
- **Publish-once handoff (Mythos #3).** A stage writes each output block once, at an address no workgroup has read in this launch, then bumps a ready counter. Readers use plain cached loads. Today every shared read is a device-scope atomic that skips L0 and GL1. Mythos claims 0.36 to 0.60 ms per pass; that overlaps the 1.9 ms of stage cost above and is not added to it. It holds only if a line reused in a later launch is never served stale. C22 tests exactly that. Until then the atomics stay.
- **Stage share (Mythos).** A T=8 pass is 4.55 ms of bytes over 240 stages: 19 us per stage. 3 to 5 us of overhead is 16% to 26% of it. Same conclusion as above.
- **Effort.** M. Register pressure is the risk: above 96 VGPRs occupancy falls from 16 to 12 waves.
- **Source.** Neon (T3), prior art, Mythos (#3), DeepSeek (#5, #9, #12), Grok (#7).

### 2. Dead-output elision in prefill

- **Mechanism.** Layer 39 is a QSA layer. For every prompt token but the last, nothing reads its attention output or its MoE output. Those tokens compute K, V and indexer keys in layer 39 and stop.
- **Arithmetic.** Skipped per token: 60.3 M of 2,770 M MAC (2.2%), one tenth of QSA attention and indexer scoring, and 293 MB of layer-39 expert reads per chunk. About 2.5% to 3% at 2K. Derived.
- **Gates.** Every persistent buffer is bit-identical. Off when prompt logprobs or echo are requested. The drafter taps end at layer 36 (code).
- **Prior art.** Dead-code elimination in graph compilers; lossy relatives SwiftKV, POP, RidgeFill. No exact last-layer form found in llama.cpp or vLLM.
- **Home check.** In the collectors plan (Task 29): snapshot hashes and first-token logits equal. Add a second prefill after a decode (C13).
- **Effort.** S. **Source.** Fable.

### 3. Round train with a host mailbox

- **Mechanism.** Draft, verify, greedy accept, commit and the next draft are stages of one tape. After the draft, one workgroup posts the drafted ids to a mapped host page. A host thread gathers the PLE rows (8 tokens x 16 rows x 72 B) and bumps a sequence number. The layer-1 PLE stage waits for it; layer 0 runs meanwhile.
- **From the review.** One workgroup polls at system scope, copies the reply, then signals the others at device scope. Verify writes no committed state before the PLE reply arrives, so a timeout is a plain retry. In sampling mode the host draws once per accepted token, in order.
- **Arithmetic.** Saves two launches and two syncs: 0.2 to 0.8 ms of a 9.2 ms round (2% to 9%). The cover is one layer, about 110 to 130 us (4.4 to 4.6 GB over 40 layers). The host needs 128 scattered row reads: 10 to 13 us of DRAM misses, 10 to 30 us of TLB walks, 5 to 15 us over PCIe (assumed, Neon). It fits only with a spinning helper and no page fault. A late reply costs only the overrun.
- **Launch length.** One round per launch by default. More only up to the length C4 shows is free of dropped frames. T10's 20 to 40 steps per launch is not adopted.
- **Gates.** Same stages and arithmetic. Exact.
- **Prior art.** GPUfs (ASPLOS 2013, from memory); persistent megakernels (Hazy, Mirage MPK, as named by Neon). Fusing speculative rounds and hiding the host behind layer 0 were not found.
- **Home check.** R1m in the collectors plan, made real (C3): a 10 GiB unpinned file mapping, 128 random 72 B gathers per step, desktop load, display on the XTX. Keep at p99.9 under 120 us with zero stale reads and zero aborts.
- **Fallback (DeepSeek #10).** A VRAM cache of PLE rows. Parked: the row key depends on the token and its two predecessors (`ple_resolve_rows`, `csrc/engine_iq.cu:3755`), so a hit rate needs a row-id log, and the cache takes VRAM from 1M. Built only if C3 fails.
- **Effort.** M. Needs R3a. **Source.** Fable (N2), Neon (T7, T10), Qwen (#6), DeepSeek (#10, round 2 #7).

### 4. Load-ahead tape

- **Mechanism.** Every weight stage is a LOAD task and a USE task. A workgroup with no ready USE task claims a LOAD.
  - **Own-tile form.** It reads its own next tile into LDS, at most 28 KiB so 192 workgroups stay resident. Certain to work.
  - **Touch form.** It touches the next stage's bytes so they sit in L2 or the Infinity Cache. Works only if compute loads are served from there.
- **From the review.** Credits must never block: a workgroup that cannot load goes back to polling. The expert predictor is judged by time saved at the stage barrier, not by recall.
- **Arithmetic.** Revision 1 assumed a third of the time above bytes comes back. With 6 MiB of LDS and technique 1 removing most narrow stages, a quarter is the upper case: verify 6.1 to 6.3 ms down to 5.8 to 6.0. About 3% to 8% of a round. Assumed.
- **Gates.** Loads change no arithmetic. Exact.
- **Prior art.** KV prefetch into GPU L2 (arXiv 2504.06319), PRESERVE, Fate, HOBBIT, Pre-gated MoE (ISCA 2024). A LOAD task inside one persistent kernel for VRAM-resident weights was not found.
- **Home check.** R12 in the collectors plan. Its 60 KiB LDS copy halves occupancy to 96 workgroups; add a 28 KiB run at 192 (C2). Keep at 25% less wall time. Kill the expert part below 80% recall.
- **Effort.** M. **Source.** Fable.

### 5. Union-priced window and tree

- **Mechanism.** The selector scores a candidate node by joint probability over added expert bytes, not by probability alone. Each candidate token carries a predicted expert set per layer (40 x 256 bits). First source: a table of each token id's most frequent experts. Nodes that reuse experts already in the union are nearly free.
- **Arithmetic.** One distinct expert per layer less is 47.3 MB, 0.055 ms. HumanEval already accepts 7.17 of 8, so little can be cut: from U = 38 to 34 saves 0.22 ms, 2.4%. Chat accepts about 2.5 of 8: a window of 4 at U = 20 saves 0.85 GB, about 1 ms. Assumed until simulated.
- **Not Neon's number.** T8 claims a drop from 115 to 136 experts down to 48 to 55. That starts from a 24-node tree this engine does not have.
- **Gates.** Chooses drafts only. Exact.
- **Prior art.** SoloSpec's cost-model tree sizing, Sequoia, OPT-Tree, EAGLE-2. Expert-union cost inside the tree builder was not found.
- **Home check.** Offline from the tree log, once it carries per-node expert ids (C5). Keep at 3% or more simulated tokens per millisecond on code or chat.
- **Effort.** S. **Source.** Neon (T8), Fable (D4, N3).

### 6. Grouped MoE with fixed-slot sums

- **Mechanism.**
  - **Fused FFN.** Per 16-token slice, gate and up go to 16 KiB of LDS; SiLU, multiply and quantise run in registers; down reads LDS. The intermediate never reaches DRAM.
  - **Fixed-slot sum.** Each (token, router slot 0..7) output lands in its own buffer cell. Cells are summed in slot order. The same order is used at T=1, so rule 2 holds by construction.
  - **Longest-first queues.** Active experts sorted by token count.
  - **Shader-array affinity.** Dropped unless C8 shows the ids are readable through a builtin.
  - **WGP pairs (ChatGPT #2).** Two workgroups on one WGP take neighbouring output tiles of one expert, so the activation tile is fetched once. Same dependency on C8. Windows has no cache counters for us, so it would be judged by rate alone. Parked with affinity.
  - **Token-list gather (ChatGPT #3).** Rule K4. The reference already does it.
  - **Split by token count (DeepSeek #11).** Experts with few tokens go to technique 16's kernel. Safe only under rule K9.
- **Arithmetic.** The intermediate is 2,048 x 8 x 40 x 512 x 2 B = 0.67 GB per pass, four passes: 2.7 GB, 3.1 ms per 2K chunk (1.5%). Queue order adds an unknown share. Neon claims 12 to 18 ms (7% to 10%); not supported by arithmetic.
- **Gates.** Exact. The slot order is the Gate A mechanism for MoE.
- **Prior art.** llama.cpp #29948 and #31047, hipfire's grouped MMQ, Caminus. The slot buffer as the batch-invariance rule is new here.
- **Home check.** R5's streamed WMMA runs with a routing histogram from R6. No new collector except C8.
- **Effort.** M. **Source.** Neon (T5), parent P1, ChatGPT (#2, #3), DeepSeek (#4, #11).

### 7. Threshold-carry top-512

- **Mechanism.** Keep every group scoring at least t0 while scoring. t0 is the previous token's 512th score minus a margin. With 512 to 4,096 kept, select exactly among them. Otherwise run the exact full pass.
- **From the review.** The candidate list has a fixed cap; overflow takes the full pass, never truncation. One atomic per workgroup. Release and acquire before the final selection. In verify, all 8 tokens use the committed threshold.
- **Arithmetic.** The parent spec prices a narrow indexer at 0.6 to 1.0 ms more per round at 256K to 512K. At 1M about twice that. It also removes the 16.0 MiB score matrix.
- **Gates.** The result is the same function of the scores whatever t0 was. Exact.
- **Prior art.** Dr. Top-k; threshold reuse in retrieval.
- **Home check.** R11c in the collectors plan. Add abrupt query shifts and the overflow rate (C12). Keep at second-pass rate under 5% and overflow under 2%.
- **The rule to match (revision 3).** The reference selects by bins, not by a plain top-512 (section 1.4). Threshold carry still works: keep groups scoring at least t0; the largest score is among them; build the bins from it; the result is exact when t0 is at or under the lower edge of the threshold bin, else take the full pass. The built R11c tests the plain rule. Its mechanism result stands; the rule is fixed in the Phase 2 plan.
- **Effort.** S to M. **Source.** Fable.

### 8. Two workgroups per WGP with priority

- **Mechanism.** Workgroups of 4 waves with at most 32 KiB of LDS and 96 VGPRs, two per WGP. A wave raises its priority around a WMMA burst and lowers it before its loads and unpack. One workgroup's arithmetic then overlaps the other's memory work.
- **Arithmetic.** Neon claims WMMA efficiency from 55% to 72% to 78%. No source. If real, +15% on prefill products.
- **Gates.** A scheduling hint. Exact.
- **Rule check.** It needs `s_setprio` as a compiler builtin. Not verified. If it is assembly only, it is out.
- **Prior art.** GPUOpen's WMMA note; none found for LLM kernels.
- **Home check.** C9: compile probe in CI, then 1 x 8 waves against 2 x 4, with and without priority, on a streamed GEMM. Keep at 10% more T MAC/s.
- **Effort.** S. **Source.** Neon (T2).

### 9. Prediction carry through the suffix graft

- **Mechanism.** Verify computes the target's argmax after every node, also past the first rejection. Those tokens are often right but shifted. Feed them to the next round as a suffix hint; the tree builder already grafts hints of up to 7 tokens (`SuffixHintIQ`).
- **Arithmetic.** SoloSpec reports +2% to 4% accepted length with a trained drafter and about half without. On HumanEval at 7.17 of 8 expect under 2%.
- **Gates.** Drafts only. Exact.
- **Prior art.** SoloSpec section 3.3 (MIT). Borrowed, not new.
- **Home check.** Offline from the tree log as planned: it already holds `verify` for every node (C6). Kill under 2% on code.
- **Effort.** S, host only. **Source.** SoloSpec.

### 10. Nontemporal weight streams

- **Mechanism.** Mark weight loads that are used once per step as nontemporal. Hot state then stays in the Infinity Cache: GDN state 60 MiB, selected KV 12 MB, norms.
- **Arithmetic.** The state is 0.13 GB of a 2.56 GB token. Served from cache it saves at most 0.13 ms at T=1 (4%) and the same per round (1.4%). The hot set is nearly the whole 96 MB, so the gain may be partial.
- **Excludes** the touch form of technique 4.
- **Gates.** A cache hint. Exact.
- **Prior art.** Streaming loads on CPUs. Not found for GPU inference.
- **Home check.** C10. Keep when the state reads at 1.3x or better and the disassembly shows a cache-policy bit.
- **Effort.** S. **Source.** Neon (T6).

### 11. Sixteen-column rounds

- **Mechanism.** A second draft block chained to the first, verified in one 15-node window, when the first block's confidences are high.
- **Arithmetic.** Cost: second draft 1.2 ms, 26.4 more experts per layer (1.25 GB, 1.45 ms), expert arithmetic. t16 is 12.1 to 13.2 ms against t8 of 9.2. Break-even needs 2.3 to 3.1 extra tokens per triggered round: E2 of 3.6 to 4.5 at p8 = 0.7. Expected -7% to +7%.
- **Gates.** Any draft is verified exactly. Exact.
- **Prior art.** SoloSpec's one-pass schedule, DFlare, D2SD.
- **Home check.** `p8` comes from the tree log. E2 needs C7. Keep only when (7.17 + p(trigger and 8) x E2) / (t8 + p(trigger) x (t16 - t8)) exceeds 7.17 / t8 with a measured t16.
- **Effort.** M. **Source.** Fable.

### 12. Parent-aware re-ranking, the residual

- **Mechanism.** A small learned head re-ranks each position's 16 candidates given the parent token. DFlash2's selector already has a pair term (`k_df_selector_tree_iq`), so only the headroom above it counts.
- **Arithmetic.** SoloSpec's oracle gave +9% to 14% accepted length on a drafter with no pair term. Here expect less.
- **Gates.** Drafts only. Exact.
- **Prior art.** SoloSpec LiteTree (MIT; the training code's licence is not checked).
- **Home check.** `tree-log` in the collectors plan. Drop under 5% oracle gain on code.
- **Effort.** M: training on logged trees. **Source.** SoloSpec.

### 13. Nibble-split IU4 for linear 4-bit operands

- **Mechanism.** An int8 activation becomes two unsigned 4-bit columns after a +128 bias, with a -128 x (row sum of weights) correction per block. Eight tokens fill a 16-column IU4 tile. Only where the weights are linear 4-bit: the Q4_0 drafter and 4-bit KV.
- **Arithmetic.** The draft is bound by bytes; QSA attention on 4-bit KV is 6% of a token's arithmetic. About 1% of a round.
- **Gates.** Integer products are exact in any grouping. Exact.
- **Prior art.** AWE, MSD, llama.cpp's note on IU4.
- **Home check.** R5n in the collectors plan, run VRAM-cold at the real shapes with bias and correction. Kill under 15% over IU8 (Neon's bar; the plan's 1.6x is a register-only target). Needs the nibble order (C11).
- **Effort.** M. **Source.** Fable (N4), Neon (T1's split).

### 14. Lossy prefill

All three are prefill-only. Decode modes share the same prefill, so Gate A as defined holds. Each needs Gate B, and the floor has zero margin at 148.

| Arm | Mechanism | Gain | Risk |
|---|---|---|---|
| 4-bit activations on IU4 (N6, T1 Mode B) | Expert weights as the signed 4-bit plane m (w = 8m + 4, with 62 read as 60); activations 4-bit with one scale per 32 | Experts are 1.10 G of 2.71 G MAC. Halved: x1.26 on products at best; x1.10 to x1.20 with unpack | High. In-house precedent: 149 to 145 and 152 to 148 on HumanEval (`benchmarks/rtx5090_prefill_w23/SUMMARY.md`) |
| Router-mass truncation (T12) | Prompt tokens except the last 32 drop trailing experts once router mass passes a threshold, minimum 4 | Routed products down about 30%: x1.10 to x1.15 | Unknown. Changes which experts run |
| IU4 indexer screen (from T11) | Not adopted. Technique 7 removes the same cost exactly | | |
| Sensitivity-weighted requant (GLM T6) | Dense down to about 2.5 bits, hot experts up, cold down, byte-neutral | GLM: 8% to 11% fewer round bytes | Parked. The hot and cold expert move is Phase 1's mixed track already. The dense downgrade is new, lossy, and the margin is zero |

- **Home check.** Simulate on the reference path first, HumanEval-164 and logit agreement. Kill any arm under 148. Only then a microbenchmark; kill under 1.5x on the expert product.
- **Effort.** M each. **Source.** Fable (N6), Neon (T1 B, T12).

### 15. Tiered KV

- **Mechanism.** Full INT4 KV in page-locked host memory, a 3 GiB hot ring in VRAM, misses fetched during the layer's projections.
- **Status.** Not needed by the numbers of section 5. Built only if the measured paging threshold is below 21 GiB.
- **Cost.** 3 GiB more page-locked RAM on a 32 GB machine, and a second mailbox-class mechanism.
- **Gates.** Tiering is exact.
- **Home check.** C4 decides. **Effort.** M to L. **Source.** Neon (T11).

### 16. Few-column dot2acc kernel

- **Mechanism.** For an expert with 1 to 8 tokens, each token column runs its own chain of `v_dot2acc_f32_f16`: two FP16 products added to an FP32 sum. Two independent chains sit side by side in the source so the compiler can pair them into one dual-issue instruction. Operands follow rule K1: integer grid values and int8 activations.
- **Why it is here.** Section 6 has "peak at risk" for want of a few-column kernel. A 16-column WMMA tile with 3.5 live columns wastes 78% of its products. This is the only candidate anyone has named.
- **Arithmetic.** Peak needs 10.5 T MAC/s useful at 3.5 tokens per expert (section 2). WMMA at 50% of its 61.5 T MAC/s peak and 3.5 of 16 columns gives 6.7: short. Mythos's budget: the 3-bit stream at 858 GB/s is 2.24e12 weights per second; at 1.54e13 lane-ops per second that leaves 6.9 lane-ops per weight, 13.7 with dual issue. The lane-op figure is Mythos's model, not checked. Claimed: up to 2x the MACs of half-filled tiles at T=8, about 0.5 ms per round.
- **Gates.** Under rule K1 every 32-weight sum is an integer under 2^24, so it is exact in FP32 in any order. The dot2acc kernel, an IU8 tile and an FP16 tile then give the same bits. A token's result does not depend on how many tokens share its expert. The parent's rule 2 (same bits at every T) holds by construction, and the split by token count (DeepSeek #11) is safe.
- **Rule check.** `__builtin_amdgcn_fdot2` is a builtin. Pairing is the compiler's choice. If it does not pair without assembly, the kernel is out.
- **Prior art.** dot2 instructions are used by llama.cpp's Vulkan and by mesa. A dual-issued dot2acc chain as the MAC primitive of an MoE verify was not found.
- **Home check.** C19: compile, count `v_dual_dot2acc_f32_f16` in the disassembly, then time 1, 2, 4 and 8 columns on streamed IQ3_XXS data against the IU8 tile. Keep when the pairs are there and 4 columns reach 10.5 T MAC/s useful. Kill when no pair is formed.
- **Effort.** M. **Source.** Mythos (#2), DeepSeek (#11).

### 17. Draft under the verify tail

- **Mechanism.** The drafter's taps end at layer 36. While layers 37 to 39 and the lm_head run, the drafter runs on guesses of the next round's start. On a hit the next tree is ready when verify ends.
- **What must be guessed.** Two things. First, where the walk stops, because the drafter's context is the accepted path. Second, the anchor. The anchor is the target's bonus token, the id the walk emits last (`csrc/engine_iq.cu:4187-4213`). It is unknown until the lm_head has run. So a guess is a pair (stop node, bonus token).
- **Where guesses come from.** For a stop at depth d under 7, the bonus is often one of the drafter's 16 candidates at position d+1 that the tree left out. For a round accepted to the end there is no candidate row for the next position, so there is no guess. HumanEval accepts 7.17 of 8, so most rounds there end that way.
- **Arithmetic.** A hit saves the draft, 1.02 ms on the 4090, 11% of a round. With hit rate h the gain is at most 11% x h. On code h is capped by the share of rounds that stop early; expect 0% to 3%. On chat, at 2.5 accepted of 8, most rounds stop early and the gain can be several percent. It is not free: K guesses share one read of the drafter's 0.29 GB, but those bytes compete with the tail's own. Assumed until measured.
- **Gates.** Proposals only. Exact.
- **Prior art.** PEARL (drafting during verification), named by the coordinator. Not fetched.
- **Home check.** C26, offline from the tree log: the share of rounds where the pair (stop node, bonus token) is among the K most likely pairs built from the tree and the candidate rows, for K = 1, 2, 4. Keep at h of 0.30 or more at K = 4 on code, or 0.50 on chat. No new engine flag.
- **Effort.** M. **Source.** GLM (T4), Qwen (#5).

### 18. Certified indexer search

- **Mechanism.** Product-quantise the indexer keys: 4 subspaces of 32 dimensions, 256-entry codebooks, plus a rounded-up residual norm per group. A first pass scores the 4-byte codes and gives each group an upper bound. Exact keys are read only for groups whose bound reaches the threshold bin. Ties and rounding go outward.
- **Arithmetic.** At 1M the keys are 33 MB per QSA layer, 330 MB per pass, 0.38 ms. Codes are 1 B per token: 10 MB per pass. If 10% of groups survive, the pass reads about 43 MB: 0.33 ms saved per round. ChatGPT multiplied by 8 tree nodes; that is wrong, since one pass over the keys serves all window queries.
- **With technique 7.** They stack. Threshold carry shrinks the selection; this shrinks the scoring bytes.
- **Gates.** Exact if it returns the reference's bin selection (section 1.4). A bound may only ever add candidates.
- **Risk.** Such bounds are loose in high dimensions. The same idea on the lm_head was judged 10 times too loose by Mythos and Neon.
- **Home check.** C28, offline: the surviving fraction on real dumped keys and queries at 256K. Keep at 10% or less. Needs a key dump flag.
- **Effort.** M. **Source.** ChatGPT (#1), GLM (T2).

### 19. Shortlist draft head

- **Mechanism.** The drafter scores about 8K rows instead of 98,304: the context's tokens, the previous verify's top 64 per node, and 4,096 frequent ids.
- **Arithmetic.** The head is 0.105 GiB of the 0.29 GB a draft reads: 0.13 ms, 1.4% of a round. Mythos's 4% is against the full head, which the plan does not use. A drafted token outside the shortlist ends the round early. With miss rate e per token the loss is about 3.4 x e. Break-even is e = 0.4%.
- **Triage corrected.** Mythos's go line of 99% coverage would lose 3.4% to gain 1.4%. The go line is 99.8%.
- **Gates.** Proposals only. Exact.
- **Prior art.** FR-Spec and VocabTrim for the static list. Seeding from verify logits was not found.
- **Home check.** C27, offline: coverage of accepted draft tokens. Keep at 99.8% or more.
- **Effort.** S. **Source.** Mythos (#5).

### 20. Expert address phases

- **Mechanism.** Pad each expert's start to a different 256 B phase inside a 4 KiB page, so parallel streams do not land on the same memory channel phase.
- **Arithmetic.** Worth about 1 ms per round if streams run at 700 instead of 858 GB/s. Worth nothing if they already reach 858.
- **Gates.** A layout change. Exact.
- **Home check.** C25: sweep the phase in the streaming test. Keep when the best phase beats the worst by 5% or more.
- **Effort.** S. **Source.** ChatGPT (#4).

### Killed or parked

| Idea | Verdict | Reason |
|---|---|---|
| Exact IU4 for IQ3_XXS (seed 1, T1 Mode A) | Killed | Four IU4 products against one IU8; the 62 term is dense |
| Rank-1 tree evaluation for GDN (T9) | Killed | The reference reads the state once already. The rank-1 form sums in another order than T=1 decode, so rule 2 fails. C14 records it |
| Blelloch prefix scan for GDN prefill (T4) | Parked | Large effort. The chunk chain is about 3 to 9 ms of a 2K prefill (derived) |
| Host PLE reduction (T7) | Killed | Rows are concatenated, not summed |
| Launches of 20 to 40 steps (T10) | Parked | Display frames; section 4 |
| Bit-plane lm_head (N7) | Parked | Small gain (0.105 GiB; 5% of T=1 bytes at best). The bound's slack may equal the top-1 margin. Needs the host tool the collectors plan deferred |
| Cluster bounds for the lm_head; early router; codebook tables; zero skipping; entropy coding; bound-pruned indexer; draft during verify; CPU expert tiles | Killed in revision 1 | Unchanged |
| SoloSpec self-drafting | Watch | Needs an adapter trained on the 35B model |
| Indexer bypass at short context (Mythos x1) | Already in the reference | Section 1.4. Kept as rule K8, no gain |
| Layer-0 projections once per unique token id (Mythos x2) | Parked | 0.5% to 0.7% of prefill MACs. Small |
| lm_head bound pruning (GLM T2, Qwen #7, ChatGPT) | Parked, no collector | Three independent estimates put the bound far above the top-1 margin. The triage kept an offline test; it needs a head-input dump and a host C++ tool, which is too much for an idea expected to fail |
| VALU beside WMMA on one GEMM (GLM T1) | Day-one kill test | WMMA issues on the same SIMD as VALU. C24; expected to fail |
| Lazy verify by spine (GLM T3), depth-first verify (Grok #5), verify split by union (DeepSeek round 2 #3) | Killed | Acceptance is known only after the last layer. A second pass reads the 2 GB of dense weights again |
| Arithmetic IQ3 dequant (GLM T7), exception-split bit trick (Qwen #1) | Killed | IQ3_XXS stores an 8-bit index into a table of four magnitudes, not a 3-bit code per weight (section 1.4) |
| Diagonal-batched WMMA (Qwen #3) | Killed | Wastes 15 of 16 products |
| Entropy-coded expert tiles (Qwen #4) | Expected to die | C29 measures the entropy. Kill above 2.9 bits per weight |
| FP16 accumulation (DeepSeek round 2 #5) | Killed | Same WMMA rate as FP32 accumulation on this card |
| Hot experts held in L2 (DeepSeek round 2 #1), cache pinning (DeepSeek #3, Grok #4) | Killed | A step reads each expert once; four per layer are 189 MB against a 96 MB cache |
| LDS bitmap of selected groups (DeepSeek #7), GDN state in LDS (DeepSeek #6, Grok #2) | Killed | Do not fit in 6 MiB of LDS |
| Magnitude-clustered IU4 tiles (Grok #1), host AVX-512 PLE (Grok #3), GDN and QSA overlap (Grok #6) | Killed | Per the Grok file. Checked: the reasons hold |
| VOPD pairing of dequant and dot (DeepSeek #1) | Measurement only | C19 reports the pair count of the compressed-operand loop |
| Self-limiting prefill kernel (DeepSeek #2), CU partitioning (DeepSeek #15), 3-bit KV (DeepSeek #13) | Not needed | Section 4 splits prefill by layer group; 1M fits at INT4 |

## 3A. Design rules for the fast-path kernels

These are not options to rank. Every fast-path kernel follows them. Each names what the Phase 2 plan must test. They are numbered K1 to K9 so they are not mixed up with the parent spec's rules; "rule 2" alone always means the parent's: the same bits at every window size.

### Rule K1. Integer-coded weight operands, scale after the sum

- **Rule.** A product's weight operand is the integer grid value with its sign: at most 62 in size for IQ3_XXS. The block scale is applied once, to the sum.
- **Decode and verify.** Activations are int8 in blocks of 32 with one scale each, as in the reference (`csrc/ggml_iq_common.cuh:518-530`). A 32-weight sum is at most 32 x 62 x 127 = 251,968. It is exact in int32 and in FP32. Then one multiply-add applies `d x (2s+1)/4` times the activation scale.
- **Prefill with FP16 activations (Mythos #1).** The 4-bit sub-block scale folds into the operand: `(2s+1) x m` is at most 31 x 62 = 1,922. That is under 2,048, so it is exact in FP16. `d/4` is then applied once per 256 columns.
- **Why it is an exactness rule.** A scaled weight `d x (2s+1)/4 x m` needs up to 22 significant bits. FP16 keeps 11. A path that feeds scaled FP16 weights rounds every weight, and nothing flags it. That is a silent Gate B loss. Mythos found this; the arithmetic is checked here.
- **Limits found in this revision.**
  - BF16 keeps 8 bits. It holds `m` but not `(2s+1) x m`. The folded form is FP16 only.
  - With int8 activations the fold stops at 32 columns, because each token's block of 32 has its own scale.
  - With FP16 activations the 256-column sum is an ordinary rounded FP32 sum in a fixed order. The operands are exact; the sum is not an integer. Its worst case, 256 x 1,922 x 127, is above 2^24 even for integer inputs.
- **What it buys.** Under this rule the int8 form gives the same bits from an IU8 tile, an FP16 tile and a dot2acc chain. Kernel choice can then depend on token count without breaking rule 2 of the parent spec (rule K9 below).
- **Test.** C23: a host test over every (scale, magnitude, sign) operand and every FP16 `d`; then one expert product on the card against float64.
- **Source.** Mythos (#1), Qwen (#2), GLM (T7's scale part). The integer form is the reference's own.

### Rule K2. Compressed operands in prefill GEMMs

- **Rule.** A prefill GEMM keeps its activations in LDS, gathered by token index, and decodes weights from their 3-bit form straight into registers. No expanded weight tile is written to memory.
- **Why.** Expanded FP16 weights are 512 B per 256 weights; IQ3_XXS is 98 B. The operand stream through L2 is 5.2 times smaller. Mythos puts the need at 2.07 TB/s of operands into registers at 54% of WMMA peak, which no memory level here supplies for expanded tiles. Mythos's figure; not derived again.
- **Go or no-go.** C21: at least 75 TFLOPS with the decode included.
- **Source.** Mythos (#6), Qwen (#1, #2). Weights decoded to registers is known (Marlin, llama.cpp MMQ).

### Rule K3. Repack to operand order at load

- **Rule.** Weights are repacked once, at load, into the order the WMMA B operand reads, with zero extra bytes. The reference does this for its tensor cores (`csrc/kernels_iq_w4.cuh:66-76`, `:203`).
- **Source.** Qwen (#1), in-house.

### Rule K4. Indexed routed-activation gather

- **Rule.** An expert reads its tokens' activation rows through its token list. No expert-contiguous copy is made.
- **Arithmetic.** A copy would be 2.68 GB of writes per 2K prefill, 3.1 ms (ChatGPT's count).
- **Status.** The reference already gathers this way (section 1.4). The rule is: do not lose it when the activations move to LDS.
- **Source.** ChatGPT (#3).

### Rule K5. Lazy GDN commit

- **Rule.** A round does not write the GDN state when it ends. It keeps the accepted tokens' k, v, beta and decay. The next pass's state-read stage applies them, in order, to the rows it already holds in registers, before any node reads them. It then writes the row once.
- **Why it is exact.** The commit kernel and the recurrence run the same decay, dot and update in the same order (section 1.4). Moving that loop changes no operation.
- **Arithmetic.** Today: commit reads and writes 60 MiB, then verify reads 60 MiB. Lazy: one read and one write. One 60 MiB read less is 0.07 ms, plus the commit's own stages. Mythos claims 0.25 ms per round; ChatGPT's floor for an eager commit is 0.147 ms against the 4090's 0.35 ms. Expect 0.07 to 0.25 ms. Derived, and assumed at the top.
- **Found in this revision.**
  - **Pending rows need their own buffer.** A layer's projections overwrite the saved rows before its state stage runs. The pending k, v, beta and decay live in a second buffer: 8 tokens x 30 layers x 12.5 KB = 3.0 MB.
  - **Retry must stay plain.** Technique 3 says verify writes no committed state before the PLE reply. Layer 0 is a GDN layer and runs before that reply. So the lazy write goes to the layer's second state buffer, and the two pointers swap when the round ends. This costs 60 MiB of VRAM. Until the swap, a retry sees the old state and the old pending rows.
  - **Flush.** Before a snapshot, before a state dump, at the end of a request, and after a burst that accepts more than 8 tokens.
- **Owned stripes (ChatGPT #5).** Each workgroup owns a contiguous stripe of rows and writes it once. The recurrence grid already has this shape (32 x 16 workgroups of 8 rows).
- **Test.** Gate A on the fast path with lazy commit on and off; state hashes equal after a flush.
- **Source.** Mythos (#4), ChatGPT (#5), GLM (T5).

### Rule K6. Commit beside the drafter

- **Rule.** The rest of the target commit runs as tape stages beside the next draft: GDN conv state, PLE conv state, KV compaction, indexer groups. Only the drafter's own context commit comes before the drafter's attention.
- **Why it is safe.** The drafter reads the anchor, the embedding, the taps and its own KV, and none of the target's state (section 1.4). Both sides depend only on the acceptance.
- **Not GLM's first form.** A commit cannot start per layer during verify: the accepted prefix is known only when verify ends.
- **Arithmetic.** Part of technique 3's 0.2 to 0.8 ms; not added again.
- **Source.** GLM (T5), ChatGPT (#5). The reference overlaps part of it today (`csrc/engine_iq.cu:3880-3890`).

### Rule K7. Publish once, at a fresh address

- **Rule.** If C22 passes: a stage output is written once, to a line no workgroup has read, and published by a counter. Readers use plain loads. If C22 fails: device-scope atomics for all shared data, as now.
- **Source.** Mythos (#3).

### Rule K8. Dense attention up to position 2,051

- **Rule.** The fast path keeps the reference's bypass: no indexer scoring and no selection while every group fits in 512. The key projection and store still run.
- **Source.** Mythos (x1); the reference.

### Rule K9. Kernel choice by token count needs rule K1

- **Rule.** An expert may go to the dot2acc kernel or to a WMMA tile by its token count only where rule K1's int8 form is used, so both give the same bits. With FP16 activations the choice is fixed per tensor, never per count.
- **Source.** This revision, from Mythos (#2) and DeepSeek (#11).

## 4. Windows and the display

The display is on the XTX. Rules that never bend: no kernel over 250 ms; `TdrDelay` and every other registry or driver setting stay untouched.

| Risk | What happens | Design answer | Measured by |
|---|---|---|---|
| TDR | A submission over 2 s resets the device | 250 ms hard limit; tape waits bounded at 20 ms of device time without progress | R1b, R7 |
| Display frames | A long kernel may hold composition until it ends. Mid-kernel preemption on this driver is unknown | One round per launch (about 9 ms, under one 60 Hz frame). Longer launches only up to the measured safe length | C4 |
| 2K prefill as one kernel | At 8,000 tok/s a 2,048-token chunk is 256 ms: over the limit | Prefill runs as several queued launches per chunk, split by layer group, each under the C4 length. No sync between them | R7, C4 |
| Helper thread preempted | One 15.6 ms scheduler tick idles every workgroup at the PLE stage; the GPU clock drops | Helper spins on its own core at raised priority through Win32 calls only. The 20 ms bound means no abort. If p99.9 misses 120 us, technique 3 is dropped and the parent's two syncs stay | C3 |
| Host-table paging | The 10.73 GiB PLE table is an unpinned file mapping. A hard fault in a row gather is a disk read inside the mailbox wait | Prefetch the mapping at load; keep the engine's row cache; pin only under the parent's R3b conditions. Faults are counted, not assumed away | C3 |
| Stale reads of host memory | L0 and GL1 are not coherent; a kernel may read an old sequence number | System-scope atomics for every shared word; one polling workgroup | R1m |
| VRAM paging | Past the WDDM budget, allocations move to shared memory and bandwidth collapses (Strata: 8.8 to 15 tok/s, prior-art F5) | 1,024 MiB reserve; allocate nothing past the measured threshold | C4b |
| Display share moves | A browser or video can take VRAM at any time | The reserve; budget read again before each large allocation | C4b |
| Commit abort | An abort after commit starts fails the request | Unchanged from the parent D1. In a fused round the tape marks where commit begins; aborts before it are retried | R1b |

## 5. Memory at 1M

**KV and indexer (derived from the allocations).** 1,048,576 x (5,760 + 330) B = 5.95 GiB.

**Fixed part, two measured anchors.**

| Anchor | Measured | Fixed part |
|---|---|---|
| RTX 4090, current build, 16K, BF16 KV, windows to 128, chunk 2,048, embedding in VRAM, full draft head | 16.63 GiB | 16.31 GiB |
| RTX 3090, older build, 1M, INT4 KV, windows to 64, chunk 512, embedding in VRAM | 21.41 GiB | 15.46 GiB |

The engine shrinks its own windows and chunks above 262,144 tokens (`engine_iq.cu:1261-1266`). Revision 1 used the first anchor and got 22.3 GiB for the CUDA layout. The second anchor is the right one for 1M.

**Plan for the XTX.**

| Step | GiB | Status |
|---|---|---|
| CUDA layout at 1M | 21.41 | Measured, 3090, older build |
| Embedding to mapped host memory (`force_embed_uva`; parent 9.4) | -0.95 | Needs R3a |
| Reference path at 1M | 20.46 | Derived |
| Fast path extras: prefill slot buffer, HIP runtime | +0.1 to +0.4 | Assumed |
| Fast path at 1M | 20.5 to 20.9 | Derived |
| Without mapped host memory | 21.4 to 21.8 | Derived |
| Usable | 21.5 to 22.5 | Assumed |

- **Totals compared.** Revision 1: 20.9. Neon: 21.03 to 21.14. This revision: 20.5 to 20.9 with the embedding on the host. Spare: 0.6 to 2.0 GiB.
- **The reference path can run 1M** when R3a passes. Gate A at 1M is then not fast path against itself only. Revision 1 said otherwise.
- **The draft head.** The 98,304-id head saves 0.165 GiB against the full one, if the older build carried the full head. Not known, not counted.
- **Tiering (technique 15) is not needed** unless the paging threshold comes in under 21 GiB with R3a, or under 21.9 without it.

**Owner's call, 2026-12-15 (parent spec).** KV precision is chosen per run. The default profile is 512K with INT8 KV: 524,288 x (10,880 + 330) B = 5.47 GiB, under the 5.95 GiB of 1M INT4. 1M with INT4 is opt-in. Both fit by the table above.

**64-bit offsets.** Verified: each QSA layer has its own K and V buffer, 256 MiB each at 1M INT4, and the kernels index with `size_t`. Nothing wraps at 372K or 745K tokens. Rules for the fast path all the same:

- every KV, indexer and snapshot offset is `size_t` or `uint64_t`;
- no merged arena above 4 GiB without its own test;
- snapshots at 1M are about 6 GiB, so file offsets are 64-bit;
- a host test computes offsets at position 1,048,575 in each KV mode, and the card reads back rows written at positions 0, 524,288 and 1,048,575 (C15).

**The paging threshold has no measurement yet.** This PC has no AMD GPU, and no public source gives the number. The only data point is qualitative: Strata fell to 8.8 to 15 tok/s on an XTX with experts not fully resident. Collector C4b measures it:

- allocate in 256 MiB steps from 19 to 23.5 GiB;
- at each step, stream the first and the last slab and record GB/s;
- record the DXGI budget and usage (`QueryVideoMemoryInfo`) at each step;
- run once on an idle desktop and once with a browser and a 4K video;
- the threshold is the last step before any slab loses 10% of its rate or an allocation fails.

Keep the all-VRAM plan when threshold minus 1,024 MiB is at least 20.9 GiB.

## 6. Verdict per floor metric

| Floor | Verdict | Reason | Revision 1 |
|---|---|---|---|
| HumanEval 780 | Reachable, thin | Base with fused stages: 825 to 910. Without them: 690 to 750. With techniques 3 and 4: about 850 to 1,000. Rests on 7.17 tokens per round holding on Heretic-v3 with the 98,304-id head (R9). ChatGPT and GLM derive the same envelope from the other side: verify must run within 1.68x to 1.76x of its byte time, and the 4090 itself runs at 1.72x to 1.83x of its own. ChatGPT's base case is 752 | Reachable, 703 to 944 base |
| Raw 178 | Reachable, thin at the low end | 2.98 to 3.19 ms of bytes at 57% to 77%: 179 to 258 tok/s. Fused: 223 to 234 | 201 to 272 |
| Peak 1,230 | At risk | Bytes allow it (8.7 and 11.0 ms against 13.55 and 20.31). It needs 10.5 T MAC/s with 3.5 tokens per expert. One 16-column tile per expert is 298 G MAC of tile work for 64 G useful. Routed experts need a few-column kernel at a rate nobody has shown. Technique 16 is now the candidate; C19 settles it on day one at 10.5 T MAC/s for 4 columns. GDN depth at T=64 is small by arithmetic (31 M MAC per token) and is measured in C14 | At risk |
| Prefill 12,069, exact | Not expected. Decided on day one | Seven models put it at 8,000 to 11,600; none puts its expected value at the floor. Mythos gives 1 in 4. It is possible only if all four tests below pass. Without rules K1 to K3 expect 8,000 to 9,600; with them 9,500 to 11,600 | Out of reach |
| Prefill 12,069, lossy | Out of reach under the rules | Technique 14 needs 49% to 54% of peak and has a precedent of minus 4 problems against a margin of zero | Same |
| 1M context | Reachable | 20.5 to 20.9 GiB of 21.5 to 22.5. Subject to R3a and the measured threshold. Usable speed needs technique 7. Since the owner's call it is the opt-in profile; the default, 512K INT8, needs 0.48 GiB less | Fits at 20.9; reference could not run it |
| 148/164 | At risk | Zero margin. FP32 order alone moves a problem or two. Heretic-v3's own score is unknown | Same |
| Gate A | Holds | Techniques 1 to 13 and 15 to 20 change no arithmetic or keep rule 2. Technique 14 is prefill only. Rule K1 makes the int8 products order-free, so kernel choice by token count is safe (rule K9) | Holds |

**Can exact 2K prefill reach 12,069?** Not as an expectation. Revision 2 said no. Seven models have now answered:

| Model | Exact 2K prefill | Its view |
|---|---|---|
| Fable, revision 2 | 8,000 to 9,600 | out of reach |
| Neon | 9,800 to 11,200 | under the floor |
| DeepSeek | 10,500 to 11,000 | "at the edge"; rests on two ideas that died |
| Grok | 9,500 to 10,800 | not reachable |
| GLM | 9,500 to 11,300, most likely 10,500 | 85% to 90% of the floor |
| Qwen | 10,800 to 11,600 | borderline to unlikely |
| ChatGPT | no range | physically possible, a stretch |
| Mythos | no range | 1 in 4 |

The spread is 8,000 to 11,600. The models agree on the cause: the floor is 33.4 T MAC/s blended, 54% of WMMA peak. If non-GEMM work is 10% to 15% of prefill time, the GEMMs alone must run at 37.1 to 39.3 T MAC/s, 60% to 64% of peak, while decoding 3-bit weights. Derived.

**Day-one go or no-go.** Four microbenchmarks, all model-free, decide whether the exact floor stays a goal. They run in the first home session.

| Test | Bar | Meaning | Collector |
|---|---|---|---|
| Register-only FP16 WMMA | at least 105 TFLOPS (52.5 T MAC/s, 85% of nominal peak) | Below it the card's real peak is too low and exact prefill stops. Mythos's line | R5, `tflops_wmma_f16_reg_c16`; already built |
| IQ3_XXS-fed, compressed-operand GEMM | go at 75 TFLOPS (37.5 T MAC/s); kill under 68 TFLOPS (34 T MAC/s) | 37.5 with 10% non-GEMM time gives 33.75 blended: 12,190 tok/s, the floor. 34 gives 11,050. Between the lines the floor is restated to the measured rate. Mythos's and Qwen's lines, in one check | C21 |
| VALU beside WMMA (GLM T1) | at least 71 T MAC/s combined | Expected to fail. A pass would raise the ceiling itself | C24 |
| dot2acc dual issue (Mythos #2) | pairs present in the disassembly; 10.5 T MAC/s useful at 4 columns | Decides the ragged 41% of prefill work Mythos counts in small expert GEMMs, and the peak floor | C19 |

- All of the first two pass: exact 12,069 stays a stretch goal and Phase 2 builds rules K1 to K3 first.
- The first or the second fails: the exact prefill floor is restated to the measured rate, and the owner decides. No lossy arm is taken to close the gap; technique 14's verdict is unchanged.
- Every exact technique still moves prefill by single percents: elision 2.5% to 3%, fused epilogues about 3.5%, the LDS-held intermediate 1.5%. The rate of the GEMM kernel is what decides.

## 7. Collectors to add

C1 to C18 are from revision 2. C19 to C30 follow the table. The revised collectors plan builds the model-free ones now.

| # | Measurement | How | Keep or kill number | Decides |
|---|---|---|---|---|
| C1 | Stage cost on Windows | Synthetic tape, same bytes in 480 and in 240 stages; narrow-stage time | Keep the 6-stage plan at 5 us or less per stage; restate the decode floors above 8 us | Technique 1; the HumanEval and raw verdicts |
| C2 | R12 at real occupancy | R12 part 2 with 28 KiB tasks at 192 workgroups beside the planned 60 KiB at 96; resident count reported | 25% less wall time at 192 | Technique 4, own-tile form |
| C3 | Mailbox on a real table | R1m with a 10 GiB unpinned file mapping, 128 random 72 B gathers per step, one reply address, all workgroups checking a changing checksum, desktop load; gather-time histogram; hard faults per 1,000 steps | p99.9 under 120 us, zero stale reads, zero aborts | Technique 3; whether R3b is needed |
| C4 | Frame pacing against kernel length | Kernels of 8, 16, 33, 50, 100 and 150 ms back to back for 60 s each; dropped and late frames from `DwmGetCompositionTimingInfo` | Longest length with zero added dropped frames | Launch length; prefill split |
| C4b | WDDM paging threshold | Section 5 | Threshold minus 1,024 MiB at least 20.9 GiB | 1M plan; technique 15 |
| C5 | Per-node expert ids in the tree log | `tree.jsonl` gains each node's 8 routed ids per layer (2,560 bytes per round); analyser simulates union-priced trees | 3% more tokens per millisecond on code or chat | Technique 5 |
| C6 | Prediction carry, offline | Analyser only: score a hint built from `verify` past the first rejection | 2% more accepted length on code | Technique 9 |
| C7 | Block-2 accepted length | A draft-only second pass after fully confident blocks, logged, not verified | The inequality in technique 11 | Technique 11 |
| C8 | `HW_REG_HW_ID1` layout | CI: does `__builtin_amdgcn_s_getreg` compile. Home: shader-engine, array and WGP ids per workgroup over 1,000 launches | All 12 arrays seen, none reserved, placement stable | The affinity part of technique 6 |
| C9 | Priority ping-pong | CI: does `__builtin_amdgcn_s_setprio` compile. Home: 1 x 8 waves against 2 x 4, with and without priority, streamed IU8 GEMM | 10% more T MAC/s | Technique 8 |
| C10 | Nontemporal load behaviour | CI: which cache-policy bit the builtin emits on gfx1100. Home: a 60 MiB buffer read between 2.4 GB weight streams, normal against nontemporal | State reads at 1.3x or better | Technique 10 against technique 4's touch form |
| C11 | IU4 nibble order and rate | Identity-matrix probe in R5n; IU4 against IU8 TOPS at the sustained clock | Order documented; IU4 at 1.6x IU8 or better in registers | Techniques 13 and 14 |
| C12 | Threshold carry under shifts | R11c with abrupt query changes; overflow rate of the 4,096 list | Second pass under 5%, overflow under 2% | Technique 7 |
| C13 | Elision across turns | Prefill, decode, second prefill, with and without elision | Hashes and logits equal | Technique 2 |
| C14 | GDN rank-1 tree exactness, and recurrence time | Host test: rank-1 tree evaluation against the row-sequential rule on random 16-node trees, FP32, bit compare. Selftest: recurrence stage time at T = 8, 32, 64 | Any differing bit keeps T9 killed (expected). Over 1.0 ms per round at T=64 means a chunked form is needed for peak | T9; the peak verdict |
| C15 | 1M addressing | Host offset test at position 1,048,575; snapshot section over 4 GiB round trip; on-card read-back at three positions | All equal | 1M |
| C16 | Tensor bytes by class and type | Analyser over the `check-model` listing: dense bytes at file width, lm_head type, router type | Dense at file width recorded; replaces the assumed 2.03 GB | Sections 2 and 5 |
| C17 | Magnitude 62 in real weights | Host count over the expert tensors of the IQ3_XXS file | Share recorded; over 10% raises technique 14's risk | Technique 14 |
| C18 | Draft vocabulary misses | Analyser: rounds where the target's token id is outside the 98,304-id head | Under 1% of rounds keeps the compact head; else the full head (+0.165 GiB) | HumanEval verdict; 1M total |

Added in revision 3. C19 to C29 are in the revised collectors plan (tasks 30a and 34 to 45), with C4b, C5, C8, C10, C11 and C17 from the table above. C30 is left for the Phase 2 plan.

| # | Measurement | How | Keep or kill number | Decides |
|---|---|---|---|---|
| C19 | dot2acc pairing and rate | CI: `__builtin_amdgcn_fdot2` compiles; the disassembly count of `v_dual_dot2acc_f32_f16` is reported. Home: 1, 2, 4 and 8 columns on a streamed IQ3_XXS slab against the IU8 tile, results equal to the host integer dot | Keep: pairs present and 10.5 T MAC/s useful at 4 columns. Kill: no pairs | Technique 16; peak; DeepSeek's VOPD question |
| C20 | Register-only FP16 WMMA | R5's `tflops_wmma_f16_reg_c16`, read by the day-one verdict | At least 105 TFLOPS | Exact prefill |
| C21 | Compressed-operand IQ3_XXS GEMM rate | A 256 MiB slab of IQ3_XXS blocks, activations in LDS, weights decoded into registers, FP16 WMMA with rule K1's folded operands, scale per 256 columns; checked against the host | Go at 75 TFLOPS; kill under 68 TFLOPS (34 T MAC/s) | Exact prefill; rule K2 |
| C22 | Publish-once handoff | 10^7 handoffs between WGPs in three modes: in place with atomics, in place with plain loads, fresh lines with plain loads. Fresh lines are reused in later launches | Keep: zero stale reads on fresh lines and plain loads at least 1.5x the atomic read rate. Any stale read kills rule K7 | Rule K7; technique 1 |
| C23 | Integer-coded against scaled FP16 weights | Host: all 256 (scale, magnitude, sign) operands exact in FP16; over every finite FP16 `d`, the share of scaled weights that FP16 rounds, and the largest relative error; a block dot in both forms against float64. Card: one expert product in rule K1's form against float64 | Rule K1 stands when any scaled weight is rounded (expected: most). A non-exact integer operand fails the check | Rule K1 |
| C24 | VALU beside WMMA | One GEMM with K split: WMMA waves and FMA waves in one dispatch, against WMMA alone | Keep at 71 T MAC/s combined. Expected kill | GLM T1; exact prefill |
| C25 | Expert address phases | Streams of expert-sized spans whose starts sit at one phase, at 16 spread phases, and at random phases within 4 KiB | Keep at 5% or more between best and worst | Technique 20 |
| C26 | Anchor hit rate | Offline, tree log: share of rounds whose (stop node, bonus token) pair is in the K best guesses, K = 1, 2, 4 | Keep at 0.30 on code or 0.50 on chat, K = 4 | Technique 17 |
| C27 | Shortlist coverage | Offline, tree log and step trace: share of accepted draft tokens inside the shortlist | Keep at 99.8% | Technique 19 |
| C28 | PQ-certified candidate fraction | Offline, from dumped indexer keys and queries: fraction of groups whose bound reaches the threshold bin | Keep at 10% or less at 256K | Technique 18 |
| C29 | IQ3_XXS index and sign entropy | Offline, from the GGUF: bits per weight of indices, signs and scales under an order-0 model | Kill entropy coding above 2.9 bits per weight | Qwen #4 |
| C30 | Top-512 rule equality | Host: the bin rule of `k_qsa_topk_512grp_iq` as a plain function, and threshold carry against it | Selections equal the bin rule on every case | Techniques 7 and 18. Phase 2 plan |

Already in the Phase 1b plan and still needed: `tree-log` (techniques 11 and 12), R12 (4), R1m (3), R5n (13), R11c (7), the elision equality test (2), router recall (4), the grid test.

Two fixes to that plan follow from this revision:

- Task 31's 60 KiB LDS copy cannot run at 192 workgroups (C2).
- Task 30's `meets_1p6x` uses a register-rate bar. Corrected in revision 3 after reading the built code: the check already times the two streamed kernels on a 256 MiB slab, but asks 1.6x of them. The decision number is 15% on that streamed data (`meets_15pct`).

## 8. Not verified

- GGUF tensor types of the IQ3_XXS track, and its dense bytes at file width (C16).
- Whether `s_setprio`, `s_getreg` and a nontemporal cache policy exist as builtins in the HIP SDK's clang (C8, C9, C10).
- GPU clock under sustained WMMA load; L2 and GL1 sizes; the number of shader arrays.
- Whether WDDM preempts a running compute kernel for the compositor (C4).
- Usable VRAM and the paging threshold (C4b).
- DFlash2 acceptance on Heretic-v3, and with the compact head (R9, C18).
- U for this model (R6). Every round figure uses two thirds of independence.
- Whether the 3090's 1M build carried the full draft head.
- Neon's figures for the bandwidth ridge of the draft, host gather latencies and WMMA efficiency. Used only where marked assumed.
- Papers named by Neon (Pre-gated MoE, Any-Precision LLM, Sequoia, OPT-Tree, MagicDec, EAGLE, Hazy, Mirage MPK): cited from its review, not fetched.

Added in revision 3:

- Mythos's LLVM reading: `v_dot2acc_f32_f16` as a VOPD component, `__builtin_amdgcn_fdot2` under dot10-insts on gfx1100, 8 VGPRs per WMMA operand. Not re-read here.
- The VOPD pairing rules, and Mythos's model of 64 lanes per CU clock (1.54e13 lane-ops per second).
- How `v_dot2acc_f32_f16` rounds: once, or after each product. Under rule K1 it does not matter; with FP16 activations it does (C19 compares with a host model).
- Mythos's 2.07 TB/s operand rate and its 0.36 to 0.48 floor for non-WMMA time.
- Whether a line read in one launch can be served stale from L0 or GL1 in a later launch (C22).
- Which top-512 rule the fast path will use. The built `topk512_exact` and R11c use the plain rule; the reference uses bins (section 1.4). Open for the Phase 2 plan (C30).
- PEARL, FR-Spec, VocabTrim, Marlin and ExLlamaV2 layouts: named in the outside lists, not fetched.
- Whether the step trace carries the top 64 for every verify node. C27 needs it.
- The GGUF tensor types of the IQ3_XXS track are still not in the repo; C29 and C16 read the file at home.

## Sources

- Fable revision 1 of this file (git history), with its source list: Fate, HOBBIT, Speculating Experts, MoE-CORE, PreScope, arXiv 2504.06319, PRESERVE, DFlash, DFlare, D2SD, PipeSpec, AMUSD, AWE, MSD, COMET, LiquidGEMM, SwiftKV, POP, RidgeFill, exact MIPS (arXiv 1706.01449), L2S, arXiv 2608.27460, arXiv 2603.15854, Dr. Top-k, GPUOpen WMMA on RDNA 3, GPUfs. Search summaries only.
- Neon's review and Neon's list: `docs/superpowers/research/2026-12-15-neon-review-of-novel-techniques.md`, `docs/superpowers/research/2026-12-15-neon-novel-techniques.md`.
- Revision 3's outside lists: `docs/superpowers/research/2026-12-15-deepseek-novel-techniques.md`, `-chatgpt-`, `-glm-`, `-qwen-`, `-grok-`, `-mythos-novel-techniques.md` in the same directory.
- SoloSpec: `docs/superpowers/research/2026-12-15-solospec-notes.md` (https://nvlabs.github.io/SoloSpec/downloads/SoloSpec.pdf, MIT).
- Prior art: `docs/superpowers/research/2026-12-14-gfx1100-prior-art.md`.
- Collectors plan: `docs/superpowers/plans/2026-12-15-amd-phase1b-collectors.md`.
- Code: `csrc/model_format_iq.hpp`, `csrc/engine_iq.cu`, `csrc/kernels_iq_sm86.cuh`, `csrc/kernels_iq_w4.cuh`, `csrc/ggml_iq_common.cuh`, `csrc/ggml_iq_tables_host.hpp`; `csrc/amd/arith_host.hpp` and `csrc/amd/selftest_amd.cpp` on branch `amd/p1b`.
- Logs: `benchmarks/multi_gpu/rtx4090/` (`full_run.log`, `iq_humaneval.txt`, `iq_large_edit_hybrid.txt`, `iq_pp2048_profile.txt`), `benchmarks/multi_gpu/rtx5070ti/`, `benchmarks/a2a_rtx3090_longtasks/pack_ud_iq4xs.log`, `benchmarks/rtx5090_prefill_w23/SUMMARY.md`, `docs/BENCHMARKS.md:255-262`.
