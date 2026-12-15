# Techniques toward the RTX 4090 floor on the RX 7900 XTX

Date: 2026-12-15, revision 2. Status: design proposal, no product code. Parent: `2026-12-14-amd-7900xtx-port-design.md` (section 2 goal 0 is the floor). Audience: the engineer who plans the port and the reviewer.

Revision 2 merges four sources into one ranked list:

- Fable's revision 1 of this file (N1 to N8).
- Neon's review of it: `../research/2026-12-15-neon-review-of-novel-techniques.md`.
- Neon's own list, T1 to T12, written without repo access: `../research/2026-12-15-neon-novel-techniques.md`.
- The SoloSpec notes: `../research/2026-12-15-solospec-notes.md`.

Labels on every number:

- **Measured**: a saved log in this repo (NVIDIA), or another project's own measurement on this card (prior-art survey).
- **Derived**: arithmetic from code, model dimensions or measured numbers.
- **Assumed**: not checked anywhere yet.

Nothing here is a measurement of this engine on AMD. This PC has no AMD GPU. Web sources of revision 1 were read as search summaries only.

Owner's rules, unchanged: the floor table; Gate A token-exact; Gate B quality; gfx1100 only; no hand-written assembly for now (builtins are fine); no driver or registry change, ever.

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

| # | Technique | Sources merged | Floor metric | Expected gain | Effort | Exact |
|---|---|---|---|---|---|---|
| 1 | Fused wide stages | T3, prior-art F4 | HumanEval, raw, peak, prefill | decides 690 to 750 or 825 to 910 on HumanEval | M | yes |
| 2 | Dead-output elision in prefill | N5 | prefill | +2.5% to 3% | S | yes |
| 3 | Round train with a host mailbox | N2, T7, T10 | HumanEval, peak | 2% to 9% per round | M | yes |
| 4 | Load-ahead tape | N1 | HumanEval, raw | 3% to 8% | M | yes |
| 5 | Union-priced window and tree | D4, T8, N3's pricing | HumanEval | 1% to 3%; more on chat | S | yes |
| 6 | Grouped MoE with fixed-slot sums | T5, P1 | prefill, verify | 2% to 7% prefill | M | yes |
| 7 | Threshold-carry top-512 | N8 | 1M usable | 1.2 to 2 ms per round at 1M | S to M | yes |
| 8 | Two workgroups per WGP with priority | T2 | prefill | unknown; Neon claims +15% | S | yes |
| 9 | Prediction carry through the suffix graft | SoloSpec 3.3 | HumanEval | +1% to 2% tokens | S | yes |
| 10 | Nontemporal weight streams | T6 | raw, HumanEval | up to 1.4% to 4% | S | yes |
| 11 | Sixteen-column rounds | N3 | HumanEval | -7% to +7% | M | yes |
| 12 | Parent-aware re-ranking, the residual | SoloSpec LiteTree | HumanEval | 0 to +5% | M | yes |
| 13 | Nibble-split IU4 for linear 4-bit operands | N4, T1's split | HumanEval | about 1% | M | yes |
| 14 | Lossy prefill | N6, T1 Mode B, T12 | prefill | x1.10 to x1.20 each | M | no: Gate B |
| 15 | Tiered KV | T11 | 1M | fallback only | M to L | tiering yes |

**Same idea, merged:**

- **N2, T7, T10** are one mechanism: a running kernel asks the host for data through shared memory. Kept: N2's form (one round per launch, layer 0 as cover). From T7: nothing new survives, since its row reduction is wrong and its overlap is N2's. From T10: launches longer than one round, but only up to a measured length.
- **N4, T1, N6** are one mechanism: 4-bit operands on IU4 tiles. Exact form for linear 4-bit operands: technique 13. Exact form for IQ3_XXS: dead. Lossy form (4-bit activations): technique 14.
- **T8, D4, N3's pricing rule** all price a window by its expert union: technique 5.
- **T3 and prior-art F4** are stage fusion: technique 1.
- **N1 and T6** compete for the same 96 MB cache. At most one of their cache forms ships; R12 picks.
- **T9** is what the reference recurrence already does, in a form that is not bit-exact. Killed.

### 1. Fused wide stages

- **Mechanism.** Each tile's epilogue stays in registers: output product, the 4-stream HC update, RMSNorm, and quantisation for the next product. One LDS reduction per tile for the norm and the activation scale. Router, shared-expert gate and HC down reads share one stage. No one-task-wide stage is left on the tape.
- **Arithmetic.** The model has about 12 stages per layer, 480 per step. At 4 us each: 1.9 ms. Narrow stages: 1.1 ms. Unfused T=1: 3.0 to 3.2 + 1.9 + 1.1 = 6.0 to 6.2 ms, 162 to 167 tok/s, under the 178 floor. Fused to 6 stages per layer with narrow work folded in (0.3 ms): 4.3 to 4.5 ms, 223 to 234 tok/s. T=8 verify: 4.8 to 5.0 ms of bytes + 1.3 = 6.1 to 6.3 ms; round 7.9 to 8.7 ms; 825 to 910 tok/s. Unfused: round 9.6 to 10.4 ms, 690 to 750. Derived from Caminus's Linux stage costs.
- **Prefill.** HC, norm and quantise traffic is about 5.1 GB per 2K chunk (2,048 x 80 x 32 KB; derived): 6 ms of 170.
- **Gates.** Same FP32 operations in the same order. Gate A by rule 2 of the parent spec.
- **Prior art.** Caminus (idea only, AGPL), llama.cpp Vulkan fusions (#34187), hipEngine's GDN kernel, FlashAttention-3 and CUTLASS epilogues. Known. It ranks first because the floor fails without it.
- **Home check.** Synthetic tape with the same bytes cut into 480 and into 240 stages (section 7, C1). Keep the 6-stage plan when the stage cost is at most 5 us. Above 8 us the decode floors are restated.
- **Effort.** M. Register pressure is the risk: above 96 VGPRs occupancy falls from 16 to 12 waves.
- **Source.** Neon (T3), prior art.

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
- **Effort.** M. Needs R3a. **Source.** Fable (N2), Neon (T7, T10).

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
- **Arithmetic.** The intermediate is 2,048 x 8 x 40 x 512 x 2 B = 0.67 GB per pass, four passes: 2.7 GB, 3.1 ms per 2K chunk (1.5%). Queue order adds an unknown share. Neon claims 12 to 18 ms (7% to 10%); not supported by arithmetic.
- **Gates.** Exact. The slot order is the Gate A mechanism for MoE.
- **Prior art.** llama.cpp #29948 and #31047, hipfire's grouped MMQ, Caminus. The slot buffer as the batch-invariance rule is new here.
- **Home check.** R5's streamed WMMA runs with a routing histogram from R6. No new collector except C8.
- **Effort.** M. **Source.** Neon (T5), parent P1.

### 7. Threshold-carry top-512

- **Mechanism.** Keep every group scoring at least t0 while scoring. t0 is the previous token's 512th score minus a margin. With 512 to 4,096 kept, select exactly among them. Otherwise run the exact full pass.
- **From the review.** The candidate list has a fixed cap; overflow takes the full pass, never truncation. One atomic per workgroup. Release and acquire before the final selection. In verify, all 8 tokens use the committed threshold.
- **Arithmetic.** The parent spec prices a narrow indexer at 0.6 to 1.0 ms more per round at 256K to 512K. At 1M about twice that. It also removes the 16.0 MiB score matrix.
- **Gates.** The result is the same function of the scores whatever t0 was. Exact.
- **Prior art.** Dr. Top-k; threshold reuse in retrieval.
- **Home check.** R11c in the collectors plan. Add abrupt query shifts and the overflow rate (C12). Keep at second-pass rate under 5% and overflow under 2%.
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

- **Home check.** Simulate on the reference path first, HumanEval-164 and logit agreement. Kill any arm under 148. Only then a microbenchmark; kill under 1.5x on the expert product.
- **Effort.** M each. **Source.** Fable (N6), Neon (T1 B, T12).

### 15. Tiered KV

- **Mechanism.** Full INT4 KV in page-locked host memory, a 3 GiB hot ring in VRAM, misses fetched during the layer's projections.
- **Status.** Not needed by the numbers of section 5. Built only if the measured paging threshold is below 21 GiB.
- **Cost.** 3 GiB more page-locked RAM on a 32 GB machine, and a second mailbox-class mechanism.
- **Gates.** Tiering is exact.
- **Home check.** C4 decides. **Effort.** M to L. **Source.** Neon (T11).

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
| HumanEval 780 | Reachable | Base with fused stages: 825 to 910. Without them: 690 to 750. With techniques 3 and 4: about 850 to 1,000. Rests on 7.17 tokens per round holding on Heretic-v3 with the 98,304-id head (R9) | Reachable, 703 to 944 base |
| Raw 178 | Reachable, thin at the low end | 2.98 to 3.19 ms of bytes at 57% to 77%: 179 to 258 tok/s. Fused: 223 to 234 | 201 to 272 |
| Peak 1,230 | At risk | Bytes allow it (8.7 and 11.0 ms against 13.55 and 20.31). It needs 10.5 T MAC/s with 3.5 tokens per expert. One 16-column tile per expert is 298 G MAC of tile work for 64 G useful. Routed experts need a few-column kernel at a rate nobody has shown. R5 settles it. GDN depth at T=64 is small by arithmetic (31 M MAC per token) and is measured in C14 | At risk |
| Prefill 12,069, exact | Out of reach | Needs 63% to 68% of WMMA peak, sustained, with weights streamed. Best published on this card: about 32%. Expect 8,000 to 9,600 at 45% to 50% with techniques 1, 2 and 6. Neon's own figure, 9,800 to 11,200, is also under the floor | Out of reach |
| Prefill 12,069, lossy | Out of reach under the rules | Technique 14 needs 49% to 54% of peak and has a precedent of minus 4 problems against a margin of zero | Same |
| 1M context | Reachable | 20.5 to 20.9 GiB of 21.5 to 22.5. Subject to R3a and the measured threshold. Usable speed needs technique 7 | Fits at 20.9; reference could not run it |
| 148/164 | At risk | Zero margin. FP32 order alone moves a problem or two. Heretic-v3's own score is unknown | Same |
| Gate A | Holds | Techniques 1 to 13 and 15 change no arithmetic or keep rule 2. Technique 14 is prefill only | Holds |

**Can exact 2K prefill reach 12,069?** No. Every exact technique found moves it by single percents: elision 2.5% to 3%, fused epilogues about 3.5%, the LDS-held intermediate 1.5%. The gap is 25% to 50%. Only technique 8 claims more, and its number has no source.

## 7. Collectors to add

Not in the Phase 1b plan. For the next plan revision.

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

Already in the Phase 1b plan and still needed: `tree-log` (techniques 11 and 12), R12 (4), R1m (3), R5n (13), R11c (7), the elision equality test (2), router recall (4), the grid test.

Two fixes to that plan follow from this revision:

- Task 31's 60 KiB LDS copy cannot run at 192 workgroups (C2).
- Task 30's `meets_1p6x` judges technique 13 on registers; the decision number is 15% on streamed, VRAM-cold data.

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

## Sources

- Fable revision 1 of this file (git history), with its source list: Fate, HOBBIT, Speculating Experts, MoE-CORE, PreScope, arXiv 2504.06319, PRESERVE, DFlash, DFlare, D2SD, PipeSpec, AMUSD, AWE, MSD, COMET, LiquidGEMM, SwiftKV, POP, RidgeFill, exact MIPS (arXiv 1706.01449), L2S, arXiv 2608.27460, arXiv 2603.15854, Dr. Top-k, GPUOpen WMMA on RDNA 3, GPUfs. Search summaries only.
- Neon's review and Neon's list: `docs/superpowers/research/2026-12-15-neon-review-of-novel-techniques.md`, `docs/superpowers/research/2026-12-15-neon-novel-techniques.md`.
- SoloSpec: `docs/superpowers/research/2026-12-15-solospec-notes.md` (https://nvlabs.github.io/SoloSpec/downloads/SoloSpec.pdf, MIT).
- Prior art: `docs/superpowers/research/2026-12-14-gfx1100-prior-art.md`.
- Collectors plan: `docs/superpowers/plans/2026-12-15-amd-phase1b-collectors.md`.
- Code: `csrc/model_format_iq.hpp`, `csrc/engine_iq.cu`, `csrc/kernels_iq_sm86.cuh`, `csrc/ggml_iq_tables_host.hpp`.
- Logs: `benchmarks/multi_gpu/rtx4090/` (`full_run.log`, `iq_humaneval.txt`, `iq_large_edit_hybrid.txt`, `iq_pp2048_profile.txt`), `benchmarks/multi_gpu/rtx5070ti/`, `benchmarks/a2a_rtx3090_longtasks/pack_ud_iq4xs.log`, `benchmarks/rtx5090_prefill_w23/SUMMARY.md`, `docs/BENCHMARKS.md:255-262`.
