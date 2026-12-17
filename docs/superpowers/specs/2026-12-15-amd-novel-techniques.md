# Techniques toward the RTX 4090 floor on the RX 7900 XTX

Date: 2026-12-15, revision 5 (2026-12-17). Status: design proposal, no product code. Parent: `2026-12-14-amd-7900xtx-port-design.md` (section 2 goal 0 is the floor). Audience: the engineer who plans the port and the reviewer.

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
Revision 4 answers Neon's review of revision 3 (`../research/2026-12-15-neon-review-techniques-r3.md`: 8 critical, 13 important, 9 minor) and folds in Gemini Carbon's list (`../research/2026-12-15-carbon-novel-techniques.md`). Every finding was checked against the code or redone by hand. Section 9 lists what was rejected and why. What changed:

- **Top-512 rule. [Call]** The fast path keeps the parent's L1: the exact top 512 by score, ties to the lower group index. Revision 3 moved to the reference's bin rule without saying so. That is undone. Section 1.5 defines the reference's rule exactly, because the offline tools need it.
- **Prefill operands. [Call]** The default prefill form is the int8 form: Q8_1 activations and integer weights, as the parent's rule 4 says. The FP16-activation form is now an arm that needs Gate B (rule K1).
- **Few-column kernel.** `sudot4` is the base primitive. dot2acc must beat it and be exact on integers (technique 16).
- **FP16 WMMA exactness** is not assumed any more. C23 tests it on the card, bit for bit (rule K9).
- **Hand-off.** One acquire per dependency, then plain loads on reused scratch. Fresh addresses are a measured alternative only (rule K7).
- **Bars corrected:** C19, C20, C21, C22, C25, C27 and C4b (section 7). The memory plan has a wider range (section 5).
- **New:** technique 21 (KV-group union gather), rules K10 to K12, section 3B (what survives if R1b fails), collectors C31 to C33.
- **Dropped:** C24, VALU beside WMMA.

Revision 5 adds the useful ideas from the open-source engine qwengine, as our own designs. The source is our review of it: `../research/2026-12-17-qwengine-review.md`.

- **[Owner, 2026-12-17]** "Re-implement ideas, add to design/plan. Let's not copy any code." qwengine's code is a source of ideas only. Nothing here copies, ports or pastes its code, headers or tables. Every entry is written from our own code and facts, so no Apache NOTICE is needed. The credit is this paragraph and the source line at the end.
- Each idea was checked against our code first (section 1.6). Several were already ours. Section 3C is the review: a verdict per idea, and where the evidence is thin.
- **New:** techniques 22 to 28, rules K13 to K16, two details added to rule K5, collectors C34 to C39, a restated raw estimate (section 2).
- **Merged:** technique 19 is now an arm of technique 26.
- **Nothing here is measured.** qwengine's speeds are its README figures. Every number marked assumed in the new parts is for Gemini Carbon's review to test.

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
| Experts, IQ3_XXS track | 11.28 GiB for 10,240 experts; 1.183 MB each; 47.3 MB per distinct expert across 40 layers. That is 96.3 B per 256 weights, not 98: the track mixes types (`csrc/kernels_iq_w4.cuh:76`, "39.5 / 40 layers"). A pure IQ3_XXS expert is 1,204,224 B | Measured (`benchmarks/multi_gpu/rtx4090/full_run.log:340`), then derived | Not stated |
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
| L2 6 MiB; GL1 256 KiB per shader array; 12 shader arrays in 6 shader engines; L0 32 KiB per CU; 96 MiB Infinity Cache | Neon's figures. Neon calls them settled; no source on this PC | Assumed |
| What `multiProcessorCount` reports | 48 or 96. R0 logs it as `cu`. No grid is sized from it alone: every grid is the occupancy query times that count, as R1b does (`csrc/amd/selftest_amd.cpp:1511-1513` on `amd/p1b`) | Unknown until R0 |
| What a device-scope acquire compiles to on gfx1100 | The load carries `glc`; then `buffer_gl1_inv`, then `buffer_gl0_inv`. A publish waits on `s_waitcnt_vscnt` first | Measured in CI on the built tape (`.github/workflows/amd.yml:147-165` on `amd/p1b`) |
| Whether compute loads are served from the Infinity Cache | Unknown | R12 part 1 measures it |
| `__builtin_nontemporal_load` cache policy on gfx1100 | Unknown. gfx11 prints `glc`, `slc` and `dlc` on loads (the CI listing above shows `glc`). Neon: only `dlc` skips the Infinity Cache; `slc` is an L2 hint. The builtin may set none of them | C10 reads the bits |
| `s_setprio` and `s_getreg` as builtins; the `HW_REG_HW_ID1` bit layout; IU4 nibble pairing | Unknown | C8, C9, C11 |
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
- **The top-512 rule: revision 3 said "match the bin rule". Revision 4 takes that back.** See section 1.5.

### 1.5 Facts checked for revision 4

| Fact | Value | Where |
|---|---|---|
| The reference top-512 rule, exactly | Below this table | `csrc/kernels_iq_sm86.cuh:2105-2208` |
| Greedy lm_head | Already fused: partial argmax per part, no full logit row is written. Full logits are written only in sampling mode and under `--trace`, 16 rows at a time | `csrc/engine_iq.cu:4385-4398`, `:4401-4435`, `:4437-4449` |
| QSA attention gather in verify | One block per node, head group and split. Each node reads its own 512 groups. Nothing is shared across nodes | `csrc/kernels_iq_w4.cuh:2013-2082` |
| PLE row choice | A hash of the token and its two predecessors, reduced modulo each head's table size. A new n-gram lands anywhere in the table | `csrc/ple_table_iq.hpp:208-232` |
| The reference above 8 tokens | Unpacked tensors go through BLAS with FP16 or BF16 activations and dequantised weights. So the reference itself is not Q8_1 everywhere in prefill | Parent 6.3; `csrc/engine_iq.cu:868`, `:914` |
| Amdgcn builtins in the two HIP passes | The built selftest calls `__builtin_amdgcn_sudot4` and the WMMA builtins inside kernels with no guard, and builds for host and device. Only `__has_builtin` is in doubt: clang answers it for the pass's own target | `csrc/amd/selftest_amd.cpp:163`, `:188` on `amd/p1b`; clang's behaviour from memory |
| Verify top-64 rows under `--trace` | One row per node: `amd_record` copies `n` rows | `csrc/engine_iq.cu:836-848` |

**The reference's selection rule.** For one query with `n` complete groups (`n` is `(pos + 1) >> 2`), scores `v[0..n)` in FP32:

1. If `n <= 512`: select groups 0 to n-1. Stop.
2. `gm = max(0, max of v)`, with NaN ignored. `scale = 255.0f / gm` when `gm > 1e-12f`, else 0.
3. `bin(v) = v > 0 ? min(255, max(1, (int)(v * scale))) : 0`. The product is one FP32 multiply; the cast truncates. A NaN or a score of zero or less is in bin 0.
4. `tb` is the highest bin in 1..255 such that the count of groups in bins `tb` to 255 is at least 512. If there is none, `tb = 0`.
5. Select every group with `bin > tb`. That is always fewer than 512.
6. Fill up to 512 with groups whose bin equals `tb`, in ascending group index. With `tb = 0` these are the groups scoring zero or less.
7. The output is the 512 ids in ascending order.

It is not a top-512. Inside the threshold bin it takes the oldest groups, not the best ones.

**[Call] The fast path uses the parent's L1 rule:** the exact top 512 by score, NaN last, ties to the lower index, output ascending. That is `topk512_exact` as built (`csrc/amd/arith_host.hpp:167-178` on `amd/p1b`). Reasons:

- The parent made this call and says a builder overrules it only with a measured reason. There is none.
- It depends on that query's scores alone, so it is batch-invariant once the scores are (rule 2 of the parent covers the score dots: one fixed order per product).
- Threshold carry is exact for it with a two-line proof. For the bin rule the proof needs `bin(t0) < tb` evaluated with the same FP32 expression, and a full pass whenever fewer than 512 scores are positive.
- R11, R11c, `topk512_exact` and `topk512_carry` are built and green on this rule.
- HumanEval prompts stay in the dense range (rule K8), so the 148/164 floor does not depend on the rule. Not verified per prompt; the step trace's `pos` shows it.

What it costs: above 2,051 positions the fast path picks other groups than the reference. The parent expects 99% overlap. That is optimistic, since the reference fills its threshold bin by index. C30 now measures the overlap on real scores. Under 90% median overlap the owner is told before Phase 3, and the needle test and Gate B at long context decide. The bin rule stays defined above as the fallback; switching costs one host function and one kernel epilogue.

### 1.6 Facts checked for revision 5

Checked against our code before any qwengine idea was taken.

| Fact | Value | Where |
|---|---|---|
| Their side branches against our stages | Four of their five branches are already one stage of parallel workgroups here: `ab` and `qkvz` are both in `GDN_IN`; `q`, `k`, `v` and the indexer projection are all in `QSA_IN`; the router and the shared gate and up are in `MOE_GATE`; PLE key and value are in `PLE_KV`. Only the drafter-context work is a separate stage (`DF_CTX`) | Phase 2 plan, decision 7 and the contract table |
| Independent stages left in our programs | `PLE_KV` (reads staged rows only) beside `EMBED` and layer 0; the commit stages beside the next draft (rule K6); `DF_CTX`'s products beside layers 37 to 39 and the head. A layer itself is a chain of 10 or 11 stages | Plan, decision 7; section 1.4 |
| Two-stream capture on HIP | Already built as R2: two streams, fork and join events, direct against graph replay. It checks equal output and host time. It does not check that the two streams overlap | `csrc/amd/selftest_amd.cpp:865-916` on `amd/p1b` |
| KV write | K is RMS-normed, then RoPE on the first 64 dims, then quantised. V is quantised raw. Blocks of 32 with one FP16 scale each, 8 per head. INT4 codes are -7 to 7, stored offset by 8 | `csrc/kernels_iq_sm86.cuh:2281-2330` |
| KV bytes per head | INT4: 128 B of codes and 16 B of scales for K, the same for V: 288 B per head per token. Equal to qwengine's K4V4 budget | Same; review section 9 |
| Snapshot and KV mode | The header carries `kv_mode`. A load with another mode is refused | `csrc/amd/snap_trace.hpp:152` on `amd/p2`; `csrc/engine_iq.cu:4873` |
| Confidence trim | Already in the reference, two forms. The chain selector stops at a cumulative probability under `--df-conf` (0.35 when the tree is off). The tree selector stops at `tree_stop_p` (0 on a full-VRAM card, 0.22 with offload). The 4090 floor run used the full 8-node tree | `csrc/kernels_iq_sm86.cuh:4218-4235`, `:4271-4286`; `csrc/engine_iq.cu:3580-3592`, `:4939` |
| In-context lookup | Already in the reference: a 4-gram index over this request's history, with a window that grows from 8 to 128 on full accepts | `csrc/engine_iq.cu:4075`, `:4091-4100` |
| Cross-request memory | None. The history index is per request | Same |
| Draft head | The first 98,304 ids plus four tiles for the special-token tail, as a Q4_0 copy of the lm_head rows | `csrc/engine_iq.cu:1388-1394`, `:4654` |
| GDN pending records | Ours: two banks of 8 rows per layer, holding post-conv k and v, raw beta and alpha. Theirs: two banks of 8 columns, holding raw conv input, k, v and gates. Same shape | Plan, decision 10; review section 4 |
| GDN prefill prepare | One block per value head and chunk (grid 32 by chunks). The 32 value heads share 16 key heads, so each Gram product is computed twice | `csrc/engine_iq.cu:2895`; `csrc/model_format_iq.hpp:123-128` |
| HIP virtual memory calls on Windows | Not checked. No HIP SDK on this PC | C39 |
| A variable byte-permute builtin (`v_perm_b32`) | Not checked. From memory the compiler emits it for constant shuffles only | CI probe in C34's task |

## 2. The floor in this card's units

Bytes use 858 GB/s (Caminus, sustained on this card, measured). U is distinct experts per layer in a window: two thirds of independent routing (assumed; R6 measures it).

| Floor | What it asks | Status |
|---|---|---|
| HumanEval 780 | A round in 9.20 ms at 7.174 tokens. Bytes at U = 38.3: dense 2.03 to 2.21 + drafter 0.29 + state 0.25 + experts 1.81 = 4.38 to 4.56 GB, 5.1 to 5.3 ms. The round must run within 1.73x to 1.80x of its byte time | Derived |
| Raw 178 | 5.62 ms per token against 2.56 to 2.74 GB (2.98 to 3.19 ms): 53% to 57% of the byte bound. Caminus reaches 57% to 77% | Derived |
| Peak 1,230 | Bursts of 32 and 64 no slower than 13.55 and 20.31 ms. Bytes at U = 109 and 148: 7.5 and 9.4 GB, 8.7 and 11.0 ms. T=64 is 210 G MAC: 145.5 G of 64-column dense work and 64.4 G of routed-expert work over 7.0 GB, at 3.46 tokens per active expert. With the dense work at 4.2 ms and 4.4 to 7.5 ms for everything else, routed experts need 5.5 to 7.5 T MAC/s useful. Their byte bound is 7.9 | Derived; the split of the non-product time is assumed |
| Prefill 12,069 | 2,048 x 2.77 G MAC in 0.170 s: 33.4 T MAC/s blended. The card's WMMA peak is 56.5 to 61.4 T MAC/s. With 10% of the time outside GEMMs the GEMMs must run at 37.1 T MAC/s (74.3 TFLOPS); with 15%, at 39.3 (78.7 TFLOPS) | Derived; clock assumed |
| 1M context | 5.95 GiB of INT4 KV and indexer keys beside the weights | Derived |
| 148/164 | The 4090 scored exactly 148 on the official model. Zero margin | Measured |

Two facts still shape everything:

1. **Arithmetic, not only bytes, decides the decode floors.** A T=8 verify is 26.2 G MAC. The one multi-column dot kernel measured on this card family ran at about 1 T MAC/s (Caminus, prior-art F2). Window dense products need WMMA.
2. **Stage count decides whether bytes are reached.** Caminus pays 3 to 5 us per weight stage beyond its bytes and 1.09 ms per token in one-task-wide stages (measured, Linux). Technique 1 is about this.

**Raw decode, restated in revision 5.** Our review puts qwengine at about 680 GB/s on the 4090, 67% of that card's nominal 1,008 GB/s, against about 47% for this engine there (derived from README speeds and shapes; no logs).

- The same share of the XTX's nominal 960 GB/s is 643 GB/s. Over 2.56 to 2.74 GB that is 235 to 251 tok/s: "about 245".
- 643 GB/s is 75% of the 858 GB/s measured sustained. So it is the top of Caminus's band (57% to 77%), not a new bound.
- The plan's own model gives less: bytes at the full 858 plus 418 stages at 4 us is 4.7 to 5.2 ms, 192 to 213 tok/s (derived; the 4 us is assumed).
- To reach 245 a token may spend only 1.0 to 1.1 ms above its byte time. With 418 stages that is 2.5 us per stage and kernels at the stream rate. Both are assumed reachable, not shown.
- So bytes are not the lever. Time above bytes is: stage cost (technique 1, B5) and what each kernel wastes inside a stage (technique 22). Rule K13 makes that visible per stage.

## 3. The ranked list

Ranked by expected gain per effort against the floor. "Exact" means Gate A is untouched and no Gate B run is needed beyond the fast path's own.

| Rank | Id | Technique | Sources merged | Floor metric | Expected gain | Effort | Exact |
|---|---|---|---|---|---|---|---|
| 1 | 1 | Fused wide stages | T3, prior-art F4, Mythos #3, DeepSeek #5, #9, #12 and round 2 #4, Grok #7, Carbon #1 | HumanEval, raw, peak, prefill | decides 690 to 750 or 825 to 910 on HumanEval | M | yes |
| 2 | 16 | Few-column expert kernel (`sudot4`, dot2acc) | Mythos #2, DeepSeek #11, Carbon #4, parent D1 | peak, HumanEval | decides peak; up to 5% per round | M | yes |
| 3 | 22 | Stage efficiency: cheap decode, shape-fixed stages | qwengine review section 1 | raw, HumanEval | raw from 192 to 213 toward 235 to 251 (assumed) | M | yes |
| 4 | 5 | Union-priced window and tree | D4, T8, N3's pricing, DeepSeek round 2 #2 | HumanEval | 1% to 3%; more on chat | S | yes |
| 5 | 7 | Threshold-carry top-512 | N8 | 1M usable | 1.2 to 2 ms per round at 1M | S to M | yes |
| 6 | 2 | Dead-output elision in prefill | N5 | prefill | +2.5% to 3% | S | yes |
| 7 | 3 | Round train with a host mailbox | N2, T7, T10, Qwen #6, DeepSeek round 2 #7 | HumanEval, peak | 2% to 9% per round | M to L | yes |
| 8 | 4 | Load-ahead tape | N1 | HumanEval, raw | 3% to 8% | M | yes |
| 9 | 6 | Grouped MoE: LDS-held FFN, queue order, step-16 tiles | T5, P1, ChatGPT #2 and #3, DeepSeek #4 and round 2 #6, Carbon #1 and #6 | prefill, verify | 2% to 7% prefill | M | yes |
| 10 | 21 | KV-group union gather in verify | Carbon #5 | peak, long context | 0.15 to 0.3 ms at T=8; over 1 ms at T=64 | M | yes |
| 11 | 20 | Expert address phases | ChatGPT #4 | HumanEval, raw | 0, or up to 1 ms per round | S | yes |
| 12 | 26 | Draft row set: compact head plus context rows (absorbs 19) | qwengine review section 2, Mythos #5, Carbon #3 | HumanEval | 0 to 1% tokens; about 0.6% more if the head can shrink (assumed) | S | yes |
| 13 | 9 | Prediction carry through the suffix graft | SoloSpec 3.3 | HumanEval | +1% to 2% tokens | S | yes |
| 14 | 10 | Nontemporal weight streams | T6, qwengine review section 1 | raw, HumanEval | up to 1.3% to 2.7%; zero if the builtin sets no bit | S | yes |
| 15 | 25 | Round sizing from a frozen cost table | qwengine review section 2 | chat; HumanEval | about 0 on code; up to 7% on chat (assumed) | S | yes |
| 16 | 18 | Certified indexer search | ChatGPT #1, GLM T2's indexer half | 1M usable | up to 0.35 ms per round at 1M | M | yes |
| 17 | 23 | Side stages on a second stream | qwengine review section 1 | HumanEval, only on the standalone launcher | 0 to 4% per round; about 0 on raw (assumed) | S to M | yes |
| 18 | 17 | Draft under the verify tail | GLM T4, Qwen #5 | HumanEval, chat | 0% to 3% on code; more on chat | M to L | yes |
| 19 | 8 | Two workgroups per WGP with priority | T2 | prefill | unknown; Neon claimed +15%, then doubted the shape | S | yes |
| 20 | 12 | Parent-aware re-ranking, the residual | SoloSpec LiteTree | HumanEval | 0 to +5% | M | yes |
| 21 | 24 | Rotated 4-bit KV (`int4h`) | qwengine review section 9 #3 | 1M quality | quality only; size unknown | M | Gate A yes; Gate B needed |
| 22 | 11 | Sixteen-column rounds | N3 | HumanEval | likely negative; break-even needs E2 of 4.5 to 6.1 | M | yes |
| 23 | 13 | Nibble-split IU4 for linear 4-bit operands | N4, T1's split | HumanEval | about 1% | M | yes |
| 24 | 14 | Lossy prefill, FP16-activation operands included | N6, T1 Mode B, T12, GLM T6, Mythos #1, Carbon #6 and #7 | prefill | x1.10 to x1.20 each | M | no: Gate B |
| 25 | 27 | Demand-paged KV | qwengine review section 6 | none; VRAM held when the context is short | no speed | M | yes |
| 26 | 15 | Tiered KV | T11, DeepSeek #13 | 1M | fallback only | M to L | tiering yes |
| - | 28 | Cross-request output ring | qwengine review section 2 | none of the floors | not planned; a labelled option | S | yes |
| - | 19 | Shortlist draft head | Mythos #5, Carbon #3 | HumanEval | now an arm of 26 | S | yes |

Revision 5's places: 22 is third because it is the raw floor's lever and costs no exactness. 26 is cheap and its measure is offline. 25 and 23 are small and mostly help where the floor is not. 24 serves quality at 1M only. 27 moves no floor. 28 is not ranked.

Why the order changed (Neon, important 6): technique 16 decides a floor; 5, 7 and 20 are small jobs; 3 is M to L once the Windows work is counted; 2 is exact and small but serves a floor that is not expected to be met; 17 is M to L for 0% to 3%; 8 and 11 lost their arithmetic.

Not ranked, because they are rules and not options: integer-coded operands, compressed-operand GEMMs, lazy commit, the token-list gather, commit beside the drafter, the fixed-slot sum, dense-tensor forms, the fused head. Section 3A.

**Same idea, merged:**

- **N2, T7, T10** are one mechanism: a running kernel asks the host for data through shared memory. Kept: N2's form (one round per launch, layer 0 as cover). From T7: nothing new survives, since its row reduction is wrong and its overlap is N2's. From T10: launches longer than one round, but only up to a measured length.
- **N4, T1, N6** are one mechanism: 4-bit operands on IU4 tiles. Exact form for linear 4-bit operands: technique 13. Exact form for IQ3_XXS: dead. Lossy form (4-bit activations): technique 14.
- **T8, D4, N3's pricing rule** all price a window by its expert union: technique 5.
- **T3 and prior-art F4** are stage fusion: technique 1.
- **N1 and T6** compete for the same 96 MB cache. At most one of their cache forms ships; R12 picks.
- **T9** is what the reference recurrence already does, in a form that is not bit-exact. Killed.

Merged in revision 3:

- **Mythos #3, DeepSeek #5, #9, #12 and Grok #7** are stage fusion or its handoff: technique 1. Mythos's fresh addresses are now only a measured alternative (rule K7).
- **Mythos #2 and DeepSeek #11** are one kernel for experts with few tokens: technique 16.
- **GLM T4 and Qwen #5** are one idea, drafting while the verify tail runs: technique 17.
- **Mythos #4, ChatGPT #5 and GLM T5** are one commit design: rules K5 and K6.
- **Mythos #1 and #6, Qwen #1 and #2** are one operand design: rules K1 to K3.
- **ChatGPT #1 and the indexer half of GLM T2** are bound-pruned indexer scoring: technique 18. It pairs with technique 7.
- **GLM T2's lm_head half, Qwen #7, ChatGPT's lm_head certificate and N7** are one family. Parked, as before.
- **DeepSeek round 2 #2** is technique 5. **Qwen #6 and DeepSeek round 2 #7** are technique 3.

Merged in revision 5:

- **qwengine's deferred GDN fold** is rule K5. Two details are borrowed there.
- **qwengine's side branches** are mostly our fused stages already (section 1.6). The rest is technique 23.
- **qwengine's confidence trim** is the reference's `--df-conf` and `tree_stop_p`. Its cost model is technique 25, which is the coarse form of technique 5.
- **qwengine's draft-vocabulary supplement, technique 19 and collectors C18 and C27** are one mechanism, a draft head with a fixed part and a per-request part: technique 26.
- **qwengine's cache hints** are technique 10. Its measured negative result (pinning small weights cost 2% of a step) agrees with our kill of cache pinning.
- **qwengine's fused norm and down kernel, its PLE flag spin, and its host-RAM codebooks** are our split reductions (plan decision 2), technique 3 with its bounded wait, and the reference as it is.

### 1. Fused wide stages

- **Mechanism.** Each tile's epilogue stays in registers: output product, the 4-stream HC update, RMSNorm, and quantisation for the next product. One LDS reduction per tile for the norm and the activation scale. Router, shared-expert gate and HC down reads share one stage. No one-task-wide stage is left on the tape.
- **Arithmetic.** The model has about 12 stages per layer, 480 per step. At 4 us each: 1.9 ms. Narrow stages: 1.1 ms. Unfused T=1: 3.0 to 3.2 + 1.9 + 1.1 = 6.0 to 6.2 ms, 162 to 167 tok/s, under the 178 floor. Fused to 6 stages per layer with narrow work folded in (0.3 ms): 4.3 to 4.5 ms, 223 to 234 tok/s. T=8 verify: 4.8 to 5.0 ms of bytes + 1.3 = 6.1 to 6.3 ms; round 7.9 to 8.7 ms; 825 to 910 tok/s. Unfused: round 9.6 to 10.4 ms, 690 to 750. Derived from Caminus's Linux stage costs.
- **Prefill.** HC, norm and quantise traffic is 5.37 GB per 2K chunk (2,048 x 80 x 32 KiB; derived): 6.3 ms of 170. One residual read and write per sublayer stays under fusion. Fused norm and quantise reductions need a fixed tree, the same at every batch size.
- **Gates.** Same FP32 operations in the same order. Gate A by rule 2 of the parent spec.
- **Prior art.** Caminus (idea only, AGPL), llama.cpp Vulkan fusions (#34187), hipEngine's GDN kernel, FlashAttention-3 and CUTLASS epilogues. Known. It ranks first because the floor fails without it.
- **Home check.** Synthetic tape with the same bytes cut into 480 and into 240 stages (section 7, C1). Keep the 6-stage plan when the stage cost is at most 5 us. Above 8 us the decode floors are restated.
- **Hand-off (Neon, critical 3; Mythos #3).** Revision 3 compared fresh addresses with a strawman, per-word atomics. The right base is what the compiler already gives: one device-scope acquire on the stage counter invalidates GL1 and L0 (measured in CI, section 1.2), and after it plain cached loads on reused scratch are correct by LLVM's memory model. Reused scratch keeps the hot set in L2; 240 fresh blocks per pass would evict it. So the tape uses one acquire per dependency and plain loads (rule K7). C22 tests that form for stale reads, with a control that must show staleness. Fresh addresses stay a measured alternative. Mythos's 0.36 to 0.60 ms per pass overlaps the 1.9 ms of stage cost above and is not added to it.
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
- **Home check.** R1m in the collectors plan (C3): the real 10.73 GiB table as an unpinned mapping, prefetched once; 128 gathers of 72 B per step spread over the whole table (the engine's rows are hashed, section 1.5, so that is the real pattern for new n-grams); RAM held back so the table competes for memory; a browser and a video running; display on the XTX. The reply is copied to the device by a whole workgroup and that copy is timed. Judged on the time from post to copied reply, less the 110 us that layer 0 covers. Keep at p99 under 100 us and p99.9 under 120 us of that lateness, zero stale reads, zero aborts.
- **Fallback (DeepSeek #10).** A VRAM cache of PLE rows. Parked: the row key depends on the token and its two predecessors (`ple_resolve_rows`, `csrc/engine_iq.cu:3755`), so a hit rate needs a row-id log, and the cache takes VRAM from 1M. Built only if C3 fails.
- **Effort.** M to L: a helper thread, an unpinned 10.73 GiB mapping, WDDM jitter. Needs R3a. **Source.** Fable (N2), Neon (T7, T10), Qwen (#6), DeepSeek (#10, round 2 #7).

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

### 6. Grouped MoE

- **Mechanism.**
  - **Fused FFN.** Per 16-token slice. Gate is computed first and held in LDS: 16 tokens x 512 x 2 B = 16 KiB. Up is streamed through registers; each up tile is multiplied with SiLU of its gate values and written back over them. Down reads that tile from LDS. Total 16 KiB, plus 4 to 8 KiB for the activation slice of rule K2: 20 to 24 KiB of the 28 KiB a workgroup may use. Revision 3 put gate and up both in LDS; that is 32 KiB and leaves no room (Neon, critical 4).
  - **Fixed-slot sum.** Now rule K10. It is a correctness rule, not an option.
  - **Step-16 token tiles (Carbon #6).** An expert's token count is padded to the next multiple of 16, not 64. Carbon puts the padding at +47.7% of routed tile work with steps of 64 and +9.8% with steps of 16. Carbon's reading of the reference; the two percentages are not re-derived here.
  - **Slicing heavy experts (Carbon #1).** A scheduling note: an expert with many tokens may be split by output rows over two workgroups so all 48 WGPs stay busy. The split changes no sum order, because each output row is still one chain.
  - **Longest-first queues.** Active experts sorted by token count.
  - **Shader-array affinity.** Dropped unless C8 shows the ids are readable through a builtin.
  - **WGP pairs (ChatGPT #2).** Two workgroups on one WGP take neighbouring output tiles of one expert, so the activation tile is fetched once. Same dependency on C8. Windows has no cache counters for us, so it would be judged by rate alone. Parked with affinity.
  - **Token-list gather (ChatGPT #3).** Rule K4. The reference already does it.
  - **Split by token count (DeepSeek #11).** Experts with few tokens go to technique 16's kernel. Safe only under rule K9.
- **Arithmetic.** The intermediate is 2,048 x 8 x 40 x 512 x 2 B = 0.67 GB per pass, four passes: 2.7 GB, 3.1 ms per 2K chunk (1.84%). Queue order adds an unknown share. Neon claims 12 to 18 ms (7% to 10%); not supported by arithmetic.
- **Gates.** Exact, under rule K10.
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
- **The rule (revision 4). [Call]** The exact top 512, ties to the lower index (section 1.5). Proof that carry is exact: if at least 512 groups score `t0` or more, every member of the exact top 512 scores at least the 512th best score, which is at least `t0`, so all of them are among the kept groups; selecting among the kept groups by the same order gives the same set. Scores of zero or less and NaN need no special case: with fewer than 512 kept, or more than the cap, the full pass runs. `t0` may be any value, so its own rounding cannot matter.
- **Rule 2.** The indexer score of a query is a product like any other: integer dots per head, then the head scales and the sum over the 4 heads in head order, the same at T=1 and in any window. With that, selection is batch-invariant.
- **Effort.** S to M. **Source.** Fable.

### 8. Two workgroups per WGP with priority

- **Mechanism.** Workgroups of 4 waves with at most 32 KiB of LDS, two per WGP. A wave raises its priority around a WMMA burst and lowers it before its loads and unpack. One workgroup's arithmetic then overlaps the other's memory work.
- **The shape is in doubt (Neon, important 1).** One FP16 WMMA tile needs 24 VGPRs (8 each for A, B and C) before any unpack state. A 96-VGPR cap is tight, and the spill report decides whether it holds. C9 therefore sweeps 2, 3 and 4 waves per SIMD at 96, 128 and 192 VGPRs before anything is concluded.
- **Arithmetic.** Neon claims WMMA efficiency from 55% to 72% to 78%. No source. If real, +15% on prefill products.
- **Gates.** A scheduling hint. Exact.
- **Rule check.** It needs `s_setprio` as a compiler builtin. Not verified. If it is assembly only, it is out.
- **Prior art.** GPUOpen's WMMA note; none found for LLM kernels.
- **Home check.** C9: the builtin probe (Task 42 reports `has_setprio`), then the wave and VGPR sweep, with and without priority, on a streamed GEMM. Keep at 10% more T MAC/s than the best shape without priority. Phase 2; it waits for the probe.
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
- **Arithmetic.** With rule K5 a step reads and writes the state once: 120 MiB, 0.126 GB, 0.15 ms at 858 GB/s. Served from cache it saves at most 0.15 ms at T=1 (2.7%) and the same per round (1.6%); half of that if only the reads are served. The hot set is nearly the whole 96 MiB, so the gain may be partial.
- **Which bit.** By Neon, only `dlc` keeps a load out of the Infinity Cache on gfx11; `slc` is an L2 hint and `glc` concerns L0. Not verified here. The builtin also needs a pointer to a scalar or an `ext_vector_type`; HIP's `uint4` struct does not compile with it.
- **Excludes** the touch form of technique 4.
- **Gates.** A cache hint. Exact.
- **Prior art.** Streaming loads on CPUs. Not found for GPU inference.
- **Home check.** C10. CI lists the policy bits on the kernel's vector loads. No bit means the builtin does nothing here and the technique is out, since assembly is not allowed. With a bit: a 2.4 GiB weight stream, then 60 MiB of state read and written and 20 MiB of KV read. Keep when that state step runs 1.3x faster after nontemporal weights and the weight stream itself is not slower by more than 3%.
- **Effort.** S. **Source.** Neon (T6).

### 11. Sixteen-column rounds

- **Mechanism.** A second draft block chained to the first, verified in one 15-node window, when the first block's confidences are high.
- **Arithmetic.** The base rate is 7.174 / 9.2 = 0.780 tokens per ms. A triggered round costs t16 - t8 more and gains p8 x E2 tokens, so break-even is E2 = 0.780 x (t16 - t8) / p8. Derived cost: second draft 1.2 ms, 26.4 more experts per layer (1.25 GB, 1.45 ms), expert arithmetic: 2.9 to 4.0 ms, so E2 of 3.2 to 4.5 at p8 = 0.7 (revision 3 had 3.6 at the low end; that was an arithmetic slip). The 4090 pays 4.25 ms for the same step (3.23 verify, 1.02 draft; measured), so a realistic XTX figure is 4.0 to 5.5 ms and E2 of 4.5 to 6.1, of a possible 8. Expected gain: at or below zero.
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
| FP16 activations with folded weights (Mythos #1; rule K1's arm), also from a decode-once ring (Carbon #6) | Unscaled FP16 activations, operands `(2s+1) x m`, scale per 256 columns | Decided by C21: built only at 1.10x the int8 form | Departs from the parent's rule 4; FP16 overflow needs a per-tile guard |

- **Home check.** Simulate on the reference path first, HumanEval-164 and logit agreement. Kill any arm under 148. Only then a microbenchmark; kill under 1.5x on the expert product.
- **Effort.** M each. **Source.** Fable (N6), Neon (T1 B, T12).

### 15. Tiered KV

- **Mechanism.** Full INT4 KV in page-locked host memory, a 3 GiB hot ring in VRAM, misses fetched during the layer's projections.
- **Status.** Not needed by the numbers of section 5. Built only if the measured paging threshold is below 21 GiB.
- **Cost.** 3 GiB more page-locked RAM on a 32 GB machine, and a second mailbox-class mechanism.
- **Gates.** Tiering is exact.
- **Home check.** C4 decides. **Effort.** M to L. **Source.** Neon (T11).

### 16. Few-column expert kernel

- **Mechanism.** For an expert with 1 to 8 tokens, each token column gets its own integer dot chain over the expert's weights. Operands are rule K1's int8 form. Three candidate primitives, in this order:
  - **`sudot4` (`v_dot4_i32_iu8`), the base.** Four signed int8 products into an int32 per instruction. It takes packed int8 straight from the decode and is exact by definition. The parent's D1 already names it for windows up to 8.
  - **`sudot4` from a pre-signed table (Carbon #4).** A 16 KiB LDS table indexed by grid byte and 4 sign bits gives four signed int8 weights in one read: 256 x 16 x 4 B. It removes the sign arithmetic from the decode. Carbon halves the magnitudes; that is not needed, since 62 fits int8. The risk is LDS bank conflicts on random reads (Neon), which only the card shows.
  - **Dual-issued dot2acc (Mythos #2).** Two `v_dot2acc_f32_f16` chains side by side for the compiler to pair. It needs int-to-half conversion, pairing that the allocator may break, and exact integer results from an FP instruction. It is used only if it beats `sudot4` by 15% and is bit-exact on integers on the card.
- **Why it is here.** A 16-column WMMA tile with 3.5 live columns wastes 78% of its products. Peak needs a kernel whose cost follows the live columns.
- **Arithmetic (Neon, critical 1).** Revision 3 asked for 10.5 T MAC/s useful at 4 columns. That is impossible on streamed data: 4 columns over a 98 B block are 4 x 256 / 98 = 10.45 MAC per byte, 8.97 T MAC/s at 858 GB/s. The 10.5 was the whole T=64 step rate. What peak needs from routed experts is 5.5 to 7.5 T MAC/s useful at 3.46 tokens per expert (section 2). A 4-column kernel with 3.46 live columns must then run at 6.4 to 8.7 T MAC/s. The low end is 71% of the 4-column byte bound; the high end is 97% and is not expected.
- **Gates.** `sudot4` and IU8 WMMA give exact int32 sums, so a token's result does not depend on which of them ran or on how many tokens share its expert. dot2acc and FP16 WMMA join that set only if C23 shows them bit-exact on the card (rule K9).
- **Rule check.** All three are builtins. No assembly.
- **Prior art.** llama.cpp uses `sudot4` as its `__dp4a` on RDNA3. A pre-signed IQ3 table in LDS and a dual-issued dot2acc chain were not found.
- **Home check.** C19: 1, 2, 4 and 8 columns on a streamed IQ3_XXS slab with random index bytes, each primitive, against the IU8 tile with 4 and 8 live columns; results equal to the host integer form. Keep the kernel when the best exact primitive reaches 6.4 T MAC/s at 4 columns. Keep the table when it beats in-register decode by 10%. Keep dot2acc when it beats the best `sudot4` form by 15%, is bit-exact on integers, and the builtin exists. The pair count in the disassembly is recorded, not judged: the rate decides.
- **Effort.** M. **Source.** Mythos (#2), DeepSeek (#11), Carbon (#4), the parent's D1.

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
- **Arithmetic.** At 1M the keys are 34.6 MB per QSA layer, 346 MB per pass, 0.40 ms. Codes are 4 B per group: 10.5 MB per pass, and 15.7 to 21.0 MB with a 2 to 4 B residual norm per group. If 10% of groups survive, the pass reads about 50 to 56 MB: about 0.34 ms saved per round. ChatGPT multiplied by 8 tree nodes; that is wrong, since one pass over the keys serves all window queries.
- **With technique 7.** They stack. Threshold carry shrinks the selection; this shrinks the scoring bytes.
- **Gates.** Exact if it returns the exact top 512 (section 1.5). A group is read exactly when its bound reaches the carried threshold `t0` of technique 7; every bound, norm and scale product is rounded up, so a bound may only ever add candidates.
- **Risk.** Such bounds are loose in high dimensions. The same idea on the lm_head was judged 10 times too loose by Mythos and Neon.
- **Home check.** C28, offline: on real dumped keys and queries at about 250K, the share of groups whose bound reaches the query's 512th best score. Keep at 10% or less. The dump flag is built (Task 43).
- **Effort.** M. **Source.** ChatGPT (#1), GLM (T2).

### 19. Shortlist draft head

- **Mechanism.** The drafter scores about 8K rows instead of 98,304: the context's tokens, the previous verify's top 64 per node, and 4,096 frequent ids.
- **Arithmetic.** The head is 0.105 GiB of the 0.29 GB a draft reads: 0.13 ms, 1.4% of a round. Mythos's 4% is against the full head, which the plan does not use. A drafted token outside the shortlist ends the round early. With miss rate e per token the loss is about 3.4 x e. Break-even is e = 0.4%.
- **Triage corrected.** The saving is 103.5 MB, 0.12 ms, 1.31% of a round (Neon). A miss ends the round at that token, so what counts is the share of accepted draft tokens lost, the missed one and those after it. The go line is a lost share of 0.65% or less, half the saving. Mythos's 99% coverage would lose more than it gains.
- **Gates.** Proposals only. Exact.
- **Prior art.** FR-Spec and VocabTrim for the static list. Seeding from verify logits was not found.
- **Home check.** C27, offline: the lost share of accepted draft tokens. Keep at 0.65% or less.
- **Effort.** S. **Source.** Mythos (#5).

### 20. Expert address phases

- **Mechanism.** Pad each expert's start to a different 256 B phase inside a 4 KiB page, so parallel streams do not land on the same memory channel phase.
- **Arithmetic.** Worth about 1 ms per round if streams run at 700 instead of 858 GB/s. Worth nothing if they already reach 858.
- **Gates.** A layout change. Exact.
- **Home check.** C25: sweep the phase in the streaming test. Keep when the best phase beats the worst by 5% or more.
- **Effort.** S. **Source.** ChatGPT (#4).

### 21. KV-group union gather in verify

- **Mechanism.** The nodes of one verify window select overlapping groups. Gather the union of their groups once per layer into L2-sized scratch, and give each node an index list into it that keeps the node's own item order.
- **Checked.** The reference shares nothing: each node's block reads its own 512 groups (`csrc/kernels_iq_w4.cuh:2013-2082`).
- **Arithmetic.** At INT8 a node reads 2,048 x 1,088 B = 2.2 MB per QSA layer: 178 MB at T=8 (0.21 ms) and 1.43 GB at T=64 (1.66 ms). Carbon assumes 65% to 85% overlap; then the union saves 0.15 to 0.3 ms at T=8 and over 1 ms at T=64. The overlap is not measured.
- **Gates.** Exact when each node's sum order is unchanged. The union is a storage choice.
- **Home check.** C32, offline from the indexer dumps: distinct groups over 8 consecutive queries, as a share of 8 x 512. Keep at 50% or less.
- **Effort.** M. **Source.** Carbon (#5).

### 22. Stage efficiency: cheap decode and shape-fixed stages

- **Why.** qwengine launches more kernels than we have stages and still uses more of its card's bandwidth (section 2). Our review names four levers. Each is taken only in a form that keeps our bits.
- **Cheap decode.** At T up to 8 the decode ALU sits on the critical path. Any decode that yields the same integer codes is exact (rules K1 and K11), so the form is free:
  - Q8_0 needs none: the bytes are the operands.
  - Sixteen-entry codes (IQ4_NL, IQ4_XS) read their value from a table held in two 64-bit registers: one select, one shift, one mask. No memory read.
  - IQ3_XXS at T up to 8 may use the pre-signed LDS table of technique 16 (B7 decides).
  - A recode inside the block at load, with zero extra bytes (B19), when it shortens the decode.
  - Not available here: hardware number converts, and a variable byte permute unless a builtin emits it. No assembly.
- **Shape-fixed stages.** Each kind has one shape. Its row count, column count and type are compile-time constants of its body, so loops unroll and K-slices are fixed. Rows per task is tuned per shape at home. Rule K14 says why that cannot change a bit.
- **Cache hints.** Technique 10, unchanged. Its C10 test decides.
- **Side work.** Technique 23.
- **Arithmetic.** Section 2. At 4 us per stage and 418 stages, a kernel set at 75% of the stream rate gives 5.8 ms per token, under the 178 floor; at 90% it gives 5.1 ms, 196 tok/s; at 100% and 2.5 us per stage, about 245. Derived from the plan's model; the stage cost is assumed.
- **Gates.** Same integers, same chain order. Exact. Each lever has a bits-equal test against `fp_row_chain`.
- **Prior art.** Shape-specialised GEMV kernels and in-register code tables are common (llama.cpp, Marlin). Idea credit: qwengine. No code taken.
- **Home check.** C34: bytes and GB/s per stage from `fast-kernels`. A lever is kept when it lifts its kind's net GB/s by 5% and by twice the run-to-run noise.
- **Effort.** M. **Source.** qwengine review, section 1.

### 23. Side stages on a second stream

- **Mechanism.** The stage program already names each stage's dependencies (`dep[4]`). The standalone launcher puts a stage with no path to the main chain on a second stream, with one event to fork and one to join. No kernel changes.
- **What is left to overlap (section 1.6).** `PLE_KV` beside `EMBED` and layer 0. The commit stages beside the next draft, which is rule K6 without the tape. `DF_CTX`'s products for all window nodes behind layers 37 to 39 and the head; only its stores wait for the acceptance.
- **On the tape** this needs nothing: a workgroup claims any stage whose dependencies are done.
- **Arithmetic.** The commit is 0.35 ms of a round on the 4090 (measured there); the PLE products read about 0.02 GB. At best 4% of a round on the standalone launcher. About zero on raw decode: every other stage already fills the card, and two full-width kernels share one memory bus. Assumed until C35.
- **Gates.** No stage's maths changes. The dependency test of the program builder (`test_deps_cover_scratch_reuse`) already replays every dep-respecting order. Exact.
- **Risk.** Two HIP streams may run one after the other on Windows. The fork and join events may cost more than they save.
- **Home check.** C35, model-free. Keep at an overlap of 1.5x or more for two half-width kernels, a narrow kernel hidden to 80% beside a full one, equal outputs, and 20 us or less per fork and join pair.
- **Effort.** S to M. **Source.** qwengine review, section 1.

### 24. Rotated 4-bit KV (`int4h`)

- **Mechanism.** Before a K or V row of one head is quantised to 4 bits, it is multiplied by the 256 by 256 Hadamard matrix over 16. That matrix is its own inverse. It spreads a few large values over all 256 dims, so each block of 32 wastes less of its 15 levels. The query is rotated the same way, so `q.k` is unchanged up to rounding. The attention output of each query head is rotated back.
- **Where, in our stages.**
  - K: after the RMS norm and RoPE, before quantisation (`QSA_IN`). RoPE is by position and does not commute with the rotation, so the rotation comes after it.
  - V: before quantisation (`QSA_IN`).
  - q: after its norm and RoPE, before it is stored as BF16 (`QSA_IN`).
  - Output: once per token and query head after the 16 splits are joined, before the gate (`QSA_MERGE`).
  - Not folded into the projection weights. The norm and RoPE sit between the K projection and the rotation. Folding V or `attn_o` would re-quantise GGML weights.
- **Size and cost.** One rotation per head: 8 butterfly stages of 256 add or subtract, in a fixed order, then a multiply by 1/16, which is exact. Per token and QSA layer: 2 K, 2 V, 16 q and 16 outputs, 73,728 operations; 0.74 M per token over 10 layers, against 2,770 M MAC. No extra bytes: the row is still 128 B of codes and 16 B of scales.
- **A mode, not a change.** `--kv int4h` is KV mode 3. Plain INT4 and INT8 stay as they are. The default profile, 512K INT8, is unchanged (owner's decision). `int4h` is a candidate for the opt-in 1M mode only.
- **INT8.** Not planned. INT8's step is 18 times finer and it already holds Gate B. Built only if `int4h` shows a gain and the owner asks.
- **Gate A.** Plain and speculative decoding use one rotation function and read one cache, so Gate A holds inside the mode. The rotation is per row, so it is batch-invariant. `fast-invariance` runs in this mode too.
- **Against the reference.** The reference has no rotation, so its snapshots cannot be loaded in this mode: the header's KV mode differs and the load is refused. Therefore:
  - The arithmetic replay (`fast-smoke`, `fast-replay`) stays in plain INT4 and INT8. It proves the kernels.
  - `int4h` is checked by a host test (rotate twice gives the row back within 2 ulp; with quantisation bypassed, attention output equals the unrotated path within a stated bound), by Gate A in the mode, and by `kv_err`: the fast path prefills the prompt itself, follows the reference's INT8 trace, and reports the top-64 logit difference for plain INT4 and for `int4h`. Reported, not judged by the 10.1 tolerances, which no 4-bit KV is asked to meet against INT8.
  - Gate B decides.
- **Gate B.** `int4h` against INT4 against INT8, on the fast path: HumanEval-164 and GSM8K-200; the needle at 256K and 512K, and at 1M on the 1M profile; one long-range task at 128K or more.
- **Prior art.** Rotation before low-bit quantisation is known (QuIP#, QuaRot). Idea credit: qwengine. No code or table taken; a Hadamard matrix needs no table.
- **Home check.** C36, in two steps. Offline first, on K and V rows from a reference BF16-KV snapshot: keep when the rotated row error is at most 0.85 of the plain one for K or V and worse for neither. Then Gate B on the card: keep when `int4h` is within 2 problems of INT8 per suite, not more than 1 below INT4 on any suite, passes every needle INT4 passes, and its median `kv_err` at 128K or more is at most 0.9 of INT4's. All bars assumed.
- **Effort.** M. **Source.** qwengine review, section 9 #3.

### 25. Round sizing from a frozen cost table

- **Mechanism.** The tree selector takes nodes best first by path probability. It adds a node only while that probability is at least `rate x step[n]`: `step[n]` is the measured extra time of an n+1 node verify over an n node one, and `rate` is the tokens per millisecond of a full round. That is the rule that maximises expected tokens per second. The table has 7 entries.
- **Checked.** The reference already trims by confidence with a fixed threshold (section 1.6). The new part is only where the threshold comes from.
- **Frozen, not learned online.** The table is measured once at home and read from a file (`--df-cost`). qwengine updates its costs from the clock while it runs. We do not: a tree that depends on the clock cannot be replayed, and the `draft` compare and the tree log need replay (rule K16).
- **Greedy only at first.** With sampling the full tree stays. A stop rule there may not read the drafted value of the node it judges, or rejection sampling is no longer exact. That form is left for later.
- **With technique 5.** Same family. Technique 5 prices each node by its added expert bytes; this prices by count. One is built, whichever C5 and C37 show ahead.
- **Arithmetic.** On the 4090 a node costs (7.27 - 5.10) / 7 = 0.31 ms (measured there). HumanEval accepts 7.17 of 8, so there is little to cut: about zero. Chat accepts about 2.5 of 8: four nodes in place of eight save about 1.2 ms of 8.6 and lose a few tenths of a token, up to 7%. Assumed until simulated.
- **Gates.** It only chooses proposals. Batch invariance makes the target's tokens the same for any tree. Exact.
- **Home check.** C37, offline from the tree log and the measured step times. Keep at 3% more tokens per millisecond on code or chat, the same bar as technique 5.
- **Effort.** S. **Source.** qwengine review, section 2.

### 26. Draft row set: compact head plus context rows

- **Mechanism.** The draft head scores a fixed part and a per-request part.
  - Fixed: the first S ids and the special-token tail. S is 98,304 today.
  - Per request: up to 512 distinct ids from the context that lie outside the fixed part, most recent first. Each is scored with its full lm_head row for the 7 drafted positions. The scores join the per-position top-16 merge as one more part, ties to the lower id.
- **Why.** A rare identifier from the prompt cannot be drafted today if its id is past 98,304. Every such token ends a round early.
- **Arithmetic.** 512 Q6_K rows are 0.86 MB per draft, about 1 us at the stream rate, and 7.3 M MAC. Free next to the 0.105 GiB head. The gain is the share of accepted tokens the misses cost, which C18 was to measure and nobody has. Assumed 0 to 1% on code.
- **The shortlist arm (technique 19).** With the per-request part in place, S may shrink. The old 8K shortlist is S = 4,096 with the previous verify's top 64 added. Its saving and its go line are unchanged: 0.12 ms per round, kept at a lost share of 0.65% or less.
- **Mixed row formats.** The fixed part is the Q4_0 copy; the per-request rows are the lm_head's own type. The two score scales differ slightly. That can only reorder proposals.
- **Gates.** Proposals only. Exact.
- **Home check.** C38, offline: one sweep over S and the per-request part, replacing C18 and C27. Keep the context rows when they recover 0.5% or more of accepted draft tokens at S = 98,304 (assumed bar). Keep a smaller S at a lost share of 0.65% or less.
- **Effort.** S. **Source.** qwengine review, section 2; Mythos (#5); Carbon (#3).

### 27. Demand-paged KV

- **Mechanism.** Reserve virtual addresses for the whole KV at load. Map physical VRAM in fixed steps as the context grows, on the host, between steps. Addresses never move, so programs, the tape and snapshots are unaffected, and a step pays nothing.
- **Calls.** `hipMemAddressReserve`, `hipMemCreate`, `hipMemMap`, `hipMemSetAccess`. Whether the Windows HIP SDK has them for gfx1100 is not known.
- **Step.** 65,536 tokens: 701 MiB at INT8, 381 MiB at INT4, indexer keys included. At that size every paged buffer grows by a whole number of 2 MiB (the granularity is assumed). Buffers smaller than that are mapped at load.
- **What it buys.** VRAM held follows the context. A short chat on the 512K INT8 default holds 0.7 GiB of KV, not 5.47. That leaves room for the desktop. It moves no floor.
- **Rules.**
  - The load still checks that the full need fits (`fp_plan`). Paging never promises a context the card cannot hold at load.
  - The budget is read again before each growth. A refused growth ends the request with a context-limit error. It never overcommits and never crashes.
  - Growth runs with no kernel in flight. Mappings never shrink within a session.
- **Fallback.** The up-front sizing as planned (`fp_kv_pick`), which stays the default until C39 passes.
- **Gates.** Storage only. Exact.
- **Home check.** C39, model-free: the calls exist and work; a kernel reads and writes across a growth boundary; the address is stable; a mapped slab streams at 0.97 of a plain one or better; one growth step takes under 20 ms at p99; freeing returns the VRAM. Bars assumed.
- **Effort.** M. **Source.** qwengine review, section 6.

### 28. Cross-request output ring (a labelled option, not planned)

- **Mechanism.** A host ring of the last 65,536 output tokens, kept across requests, indexed like the engine's in-context 4-gram lookup. A match proposes a continuation. Host only.
- **Why it is not planned.** The reference already looks up in the current request's history (section 1.6). In a chat the earlier answers are in the prompt, so that lookup finds them. The ring adds only text that was generated before and is not in the prompt now: a regenerated answer, or boilerplate across sessions. No suite of ours has that, so no gain can be shown.
- **The trap.** A benchmark that repeats one prompt replays its own warm-up answer. That is how qwengine's 1,618 tok/s arises (review, section 7).
- **Rules if it is ever built (rule K15).** Off by default. Every result line says `ring=off`, `cold` or `warm` and the ring's token count. HumanEval, Gate A, Gate B and every floor figure run with the ring off or cold. Never on when the server is bound off localhost: one client's outputs would change another client's timing.
- **Gates.** Proposals only. Exact.
- **Decided by.** The owner's word, with a logged set of real sessions to measure on.
- **Effort.** S. **Source.** qwengine review, section 2.

### Killed or parked

| Idea | Verdict | Reason |
|---|---|---|
| qwengine: kernels chosen by verify width, with their own FP32 orders | Not taken | It is why their output is not token-equal to plain decoding. Rule 2 of the parent forbids it |
| qwengine: `--spec-relaxed`; two-term 4-bit activations in prefill | Not taken | Lossy by design. The second is NVIDIA-only too |
| qwengine: DMTP drafter | Watch | A third-party checkpoint with no licence stated; its gain cannot be checked. MTP is already R9's question |
| qwengine: fused norm and down kernel that recomputes the norm in every block | Already better here | Our consumers finish the norm from per-tile partials (plan decision 2). Nothing is recomputed |
| qwengine: PLE gather overlapped by a kernel spinning on a host flag | Already ours | Technique 3, with a bounded wait. Theirs has no bound and would break the 250 ms rule |
| qwengine: byte-permute decode | Only as a builtin | Technique 22's register table does the same job in plain C. A variable permute is used only if the compiler emits it without assembly |
| qwengine: one GDN prefill prepare per key head, stripes sized to the cache | Phase 2 option | The reference prepares per value head, twice per key head (section 1.6). It changes prefill only and no decode bit. It waits for C31, with the other `PF_GDN_*` tuning |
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
| VALU beside WMMA on one GEMM (GLM T1) | Killed, C24 dropped | WMMA runs on the SIMD's own vector datapath. A wave doing VALU work takes issue slots from a wave doing WMMA on that SIMD; the sum cannot pass the WMMA peak. Neon agrees. No test is built for it |
| Fused top-64 in the lm_head epilogue (Neon, important 13) | Rule K12, no gain claimed | The greedy path already fuses the argmax and writes no logit row (section 1.5). Only sampling mode writes logits, 63.6 MB at T=64. No floor metric samples |
| Decode once into an FP16 ring in the Infinity Cache (Carbon #6) | Measured variant | It is the FP16 form, so it sits with technique 14. C21 times it beside decode-in-registers |
| GDN prefill with state in VGPRs and WMMA triangular inverse (Carbon #7) | Phase 2 design option, effort L | Changes the sum order, so Gate B, prefill only. Related to the parked T4. It waits for C31 |
| Deferred GDN commit (Carbon #2), frequency-sorted head (Carbon #3), indexer skip under 2,048 (Carbon #8) | Duplicates | Rule K5, technique 19, rule K8 |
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

These are not options to rank. Every fast-path kernel follows them. Each names what the Phase 2 plan must test. They are numbered K1 to K12 so they are not mixed up with the parent spec's rules; "rule 2" alone always means the parent's: the same bits at every window size.

### Rule K1. Integer-coded weight operands, scale after the sum

- **Rule.** A product's weight operand is the integer grid value with its sign: at most 62 in size for IQ3_XXS. The block scale is applied once, to the sum.
- **Decode and verify.** Activations are int8 in blocks of 32 with one scale each, as in the reference (`csrc/ggml_iq_common.cuh:518-530`). A 32-weight sum is at most 32 x 62 x 127 = 251,968. It is exact in int32 and in FP32. Then one multiply-add applies `d x (2s+1)/4` times the activation scale.
- **Prefill. [Call]** The default is the same int8 form: Q8_1 activations, integer weights, IU8 WMMA, and the scale applied after every 32 columns (two WMMA steps). That is the parent's rule 4, and it gives prefill the same bits as decode.
- **The FP16-activation form (Mythos #1) is an arm, not the default.** There the 4-bit sub-block scale folds into the operand: `(2s+1) x m` is at most 31 x 62 = 1,922, exact in FP16, and `d/4` is applied once per 256 columns. Neon (critical 5) is right about it:
  - It departs from the parent's rule 4, so prefill precision differs from the int8 form. That needs a Gate B run, and the floor has zero margin at 148.
  - An activation above 65,504 becomes infinity in FP16. The arm needs a guard: a tile whose largest magnitude does not fit takes the int8 form. The choice depends on the data alone and prefill is shared by every decode mode, so Gate A is not touched.
  - It is built only if C21 shows it at least 10% faster than the int8 form on the same data. It is listed under technique 14.
- **Why it is an exactness rule.** A scaled weight `d x (2s+1)/4 x m` needs up to 22 significant bits. FP16 keeps 11. A path that feeds scaled FP16 weights rounds every weight, and nothing flags it. That is a silent Gate B loss. Mythos found this; the arithmetic is checked here.
- **Limits found in this revision.**
  - BF16 keeps 8 bits. It holds `m` but not `(2s+1) x m`. The folded form is FP16 only.
  - With int8 activations the fold stops at 32 columns, because each token's block of 32 has its own scale.
  - With FP16 activations the 256-column sum is an ordinary rounded FP32 sum in a fixed order. The operands are exact; the sum is not an integer. Its worst case, 256 x 1,922 x 127, is above 2^24 even for integer inputs.
- **What it buys.** In the int8 form the integer primitives, IU8 WMMA and `sudot4`, give the same exact int32 sum. Kernel choice can then depend on token count without breaking rule 2 of the parent spec (rule K9). Whether FP16 WMMA and dot2acc give those bits too is a question for the card, not an assumption (Neon, critical 2).
- **Test.** C23. Host (built, Task 35): every (scale, magnitude, sign) operand and every finite FP16 `d`. Card (Task 46, `primeq`): 1,048,576 outputs on mixed-sign integer inputs through IU8 WMMA, `sudot4`, FP16 WMMA and dot2acc, each compared with the host's integer sum bit for bit. One differing bit removes that primitive from rule K9.
- **Source.** Mythos (#1), Qwen (#2), GLM (T7's scale part). The integer form is the reference's own.

### Rule K2. Compressed operands in prefill GEMMs

- **Rule.** A prefill GEMM keeps its activations in LDS, one K-slice of 256 columns at a time, gathered by token index, and decodes weights from their 3-bit form straight into registers. No expanded weight tile is written to memory. In the int8 form a slice for 64 tokens is 16 KiB; in the FP16 arm 16 tokens are 8 KiB.
- **Two costs the rate must include (Neon, important 11).** The 1 KiB grid is read at random, so the test slab has random index bytes, not a pattern. WMMA operands that collide on `vgpr % 4` cost about 6%; the measured rate carries that by itself.
- **Measured alternative (Carbon #6).** Decode once into a 16 MiB FP16 ring that stays in the Infinity Cache, and run WMMA from the ring. It trades VALU work per tile for cache traffic. It is the FP16 form. C21 times it beside decode-in-registers.
- **Why.** Expanded FP16 weights are 512 B per 256 weights; IQ3_XXS is 98 B. The operand stream through L2 is 5.2 times smaller. Mythos puts the need at 2.07 TB/s of operands into registers at 54% of WMMA peak, which no memory level here supplies for expanded tiles. Mythos's figure; not derived again.
- **Go or no-go.** C21, on the int8 form with the decode included, sustained over 3 s: go at 78.7 TFLOPS (the floor with 15% of prefill time outside GEMMs); 74.3 is enough only if C31 later shows 10%; stop under 68.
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
  - **Retry must stay plain, and it costs 2 MiB, not 60 (Neon, important 9).** Technique 3 says a mailbox timeout is a plain retry. Only layer 0 runs before the PLE reply, and layer 0 is a GDN layer. So only layer 0's lazy write goes to a second 2 MiB buffer, with a pointer swap when the round ends. Layers 1 to 39 write in place. **[Call]** An abort after layer 0 inside a pass that applies a lazy commit is then a commit abort, which the parent's D1 already fails the request for. Double-buffering all 60 MiB would make every such abort retryable; it is taken only if R1b or R1m shows aborts in practice.
  - **Flush.** Before a snapshot, before a state dump, at the end of a request, and after a burst that accepts more than 8 tokens.
- **Owned stripes (ChatGPT #5).** Each workgroup owns a contiguous stripe of rows and writes it once. The recurrence grid already has this shape (32 x 16 workgroups of 8 rows).
- **This is qwengine's deferred fold (revision 5).** Their verify writes per-column records and the next step folds the accepted ones in registers and writes the state once. That is this rule, down to the two banks of 8. Two details are borrowed, as designs:
  - **One column function.** The step, the fold of pending rows and the direct commit call one inline function for a column's decay, dot and update. Bit equality then holds by construction, not by two loops kept alike by hand.
  - **The count lives on the device once rounds run on the tape.** With technique 3 the accept is a tape stage. It writes the pending count and path to a device word that the next pass's state stage reads after its acquire. The host does not carry them between launches.
  - Not borrowed: folding the conv state lazily too. It would save one stage of 466 and add register pressure to the state stage.
- **Test.** Gate A on the fast path with lazy commit on and off; state hashes equal after a flush.
- **Source.** Mythos (#4), ChatGPT (#5), GLM (T5); qwengine review, section 4, for the two details.

### Rule K6. Commit beside the drafter

- **Rule.** The rest of the target commit runs as tape stages beside the next draft: GDN conv state, PLE conv state, KV compaction, indexer groups. Only the drafter's own context commit comes before the drafter's attention.
- **Why it is safe.** The drafter reads the anchor, the embedding, the taps and its own KV, and none of the target's state (section 1.4). Both sides depend only on the acceptance.
- **Not GLM's first form.** A commit cannot start per layer during verify: the accepted prefix is known only when verify ends.
- **Arithmetic.** Part of technique 3's 0.2 to 0.8 ms; not added again.
- **Source.** GLM (T5), ChatGPT (#5). The reference overlaps part of it today (`csrc/engine_iq.cu:3880-3890`).

### Rule K7. Hand-off: one acquire, then plain loads

- **Rule.** A stage is published by a device-scope release after its stores have drained. A consumer does one device-scope acquire on that stage's counter and then reads the stage's data with plain loads. Scratch is reused in place from layer to layer.
- **Why it is correct.** On gfx1100 the acquire compiles to a `glc` load followed by `buffer_gl1_inv` and `buffer_gl0_inv`, and the publish waits on the store counter; CI already asserts this on the built tape (section 1.2). After the invalidates, a plain load cannot be served from an older L0 or GL1 line.
- **If C22 finds a stale read behind an acquire:** per-word device-scope loads for all shared data, as the built tape does now.
- **Fresh addresses (Mythos #3)** are used only if C22 shows them clean without an acquire and at least 15% faster per hand-off than the form above. Their cost is L2 evictions.
- **Debug mode.** The per-word atomic form stays selectable.
- **Source.** Neon (critical 3), Mythos (#3), the parent's D1 item 5.

### Rule K8. Dense attention up to position 2,051

- **Rule.** The fast path keeps the reference's bypass: no indexer scoring and no selection while every group fits in 512. The key projection and store still run.
- **Source.** Mythos (x1); the reference.

### Rule K9. Kernel choice by token count needs rule K1

- **Rule.** Within one tensor, an expert may go to a few-column kernel or to a WMMA tile by its token count only among primitives that give the same bits. IU8 WMMA and `sudot4` do, by integer arithmetic. FP16 WMMA and dot2acc are added to that set only when C23's card test shows zero differing bits. With FP16 activations the primitive is fixed per tensor, never per count.
- **Source.** This revision, from Mythos (#2) and DeepSeek (#11).

### Rule K10. Fixed-slot sum for routed experts

- **Rule.** Each (token, router slot 0..7) expert output lands in its own buffer cell. Cells are summed in slot order, then the shared expert. The same order is used at T=1.
- **Why it is a rule (Neon, important 5).** It is what makes a token's MoE output independent of the batch. Without it Gate A fails for MoE. It was inside technique 6; the options there are now only the LDS-held FFN, the queue order and the tile step.
- **Cost.** The slot buffer in prefill: 32 to 128 MiB, counted in section 5.
- **Source.** Neon (T5), this document's revision 2.

### Rule K11. Dense tensors keep GGML's integer forms

- **Rule.** Every dense tensor is multiplied in the integer form its type defines, with Q8_1 activations and the block scale applied after the integer sum: Q8_0 (int8, one `d` per 32), Q6_K (6-bit values, an int8 scale per 16, which is one WMMA step), Q5_K and Q4_K (unsigned values with a scale and a minimum per 32; the minimum term uses the activation block sum Q8_1 already carries), IQ4_XS (table values in int8, a scale per 32). `sudot4` up to 8 columns, IU8 WMMA from 16.
- **Why it matters.** Dense tensors are 48% of a round's bytes and 78% of a T=1 step's (Neon, critical 6). They are not optional work, so there is nothing to keep or kill.
- **What is measured now.** R5 (built) times `sudot4` GEMV on streamed 4-bit data at 1, 2, 4 and 8 columns and IU8 WMMA on streamed weights. C16 lists the owner's file by class and type (Task 44a).
- **Deferred.** Per-type decode rates (C33) belong to Phase 2: the kernels they would time are the product kernels.
- **Source.** The parent's rule 4; Neon.

### Rule K12. The head stays fused

- **Rule.** The lm_head never writes a logit row on the greedy path. Each part keeps its running argmax; a second stage merges parts, ties to the lower token id. The reference already works this way (section 1.5).
- **Sampling mode** writes logits today, 16 rows at a time. Fusing the top-64 there saves 63.6 MB of writes and reads at T=64 and 8 MB at T=8. No floor metric samples, so it is Phase 2 work with no claimed gain.
- **Source.** The reference; Neon (important 13).

### Rule K13. Every weight stage reports its bytes and its rate

- **Rule.** Each kind declares the bytes one stage reads and writes: weights, state and KV. `fpk` times the stage and prints GB/s, gross and net of an empty stage on the same grid, beside the rate of a plain stream over the same bytes. `fast-kernels` lists the kinds by lost time.
- **Targets (assumed).** Net rate at 90% of the stream rate or more: fine. Between 75% and 90%: work to do. Under 75%: the raw floor is at risk from that kind (technique 22's arithmetic).
- **Not a gate.** `pass` stays correctness only. The rate is a result with its log.
- **Why a rule.** Bytes per token were our only measure, and qwengine reads more bytes and is still faster. Time above bytes has to be seen per stage to be fixed.
- **Source.** qwengine review, section 1.

### Rule K14. Tiling is free; the chain is not

- **Rule.** A row's result is one chain over its columns in ascending order (plan decision 3). Which workgroup computes the row, how many rows a task takes, and how a kernel unrolls are free. They may differ per shape and may be tuned from measurements. The column order, the sub-block order and the reduction trees may not.
- **Why.** It lets stages be specialised per shape without a Gate A question. qwengine specialises per shape and per verify width, and changes sum orders with the width. We take the first half only.
- **Test.** Every tuned body keeps the bits of `fp_row_chain`.
- **Source.** This revision.

### Rule K15. Warm state is labelled

- **Rule.** A proposal source that remembers anything from an earlier request is off by default, and every result line names its state. No floor figure, HumanEval run or Gate run uses it warm.
- **Why.** A warm ring turns a repeated benchmark prompt into a replay. Technique 28.
- **Source.** qwengine review, section 7.

### Rule K16. Proposal rules never read a clock

- **Rule.** What gets drafted and verified is a function of logged inputs: the context, the drafter's scores, and tables fixed at load. Never of a time measured during the run.
- **Why.** Output tokens would stay exact either way. But trees must replay for the `draft` compare, the tree log and tokens-per-round figures. Technique 25.
- **Source.** This revision.

## 3B. If R1b fails

The parent's rule 6 says: if R1b fails, standalone fused kernels (D1 (b)) are built instead of the persistent tape. Neon (important 12) asked what survives. Launch cost then comes back: 100 to 200 launches per step at R1's measured cost.

| Rank on D1 (b) | Id | Survives? | Note |
|---|---|---|---|
| 1 | 1 | Yes, as fused kernels | The fusion is the point; the tape was only its harness. No cross-workgroup hand-off inside a kernel, so rule K7 is not needed |
| 2 | 16 | Yes | A kernel like any other |
| 3 | 5 | Yes | Host and selector only |
| 4 | 7, 18 | Yes | Selection inside the scoring kernel |
| 5 | 2 | Yes | |
| 6 | 6, 21, 20, 10 | Yes | Layout and kernel-internal |
| 7 | 9, 12, 19 | Yes | Drafts only |
| - | 3 | No | A kernel cannot wait for the host between launches at no cost. The parent's two syncs per round stay |
| - | 4 | No | It needs idle workgroups on a tape |
| - | 17 | Weak | Only as a second stream; not planned |
| - | K5, K10, K11, K12 | Yes | Kernel arithmetic |
| - | K6 | Partly | The drafter-context commit still overlaps, as in the reference; the rest queues behind verify. Technique 23 gives the rest back if C35 passes |
| - | 22, 24, 25, 26, 27 | Yes | Kernel-internal, storage or host |
| - | 23 | Yes, and it matters most here | It is the only overlap the standalone launcher can have |
| - | K13 to K16 | Yes | Measures and host rules |

Verdicts in that case: HumanEval and raw are restated from R1's launch cost before any kernel is written. Peak and prefill depend on kernel rates and do not change.

## 3C. qwengine ideas: review

A verdict per idea, not a list of adoptions. "Keep" means it enters the design now. "Keep if measured" means a named collector decides before any product code. Gains are against our floors, not theirs. Every gain below is assumed unless marked.

| # | Idea | Verdict | Reason | Where the evidence is thin |
|---|---|---|---|---|
| 1 | Per-kernel efficiency as a goal | **Keep** the measure and the rules (K13, K14). **Keep if measured** for each lever (technique 22) | It fits: no lever changes an integer or an order. It aims at the raw floor, which is thin at the low end. The risk is register pressure in specialised bodies, and time spent tuning stages that the tape then reshapes | The 67% is our arithmetic from their README speed; they publish no logs. Our 47% is derived too. "About 245" needs kernels at the stream rate and 2.5 us stages at once (section 2). Their dequant levers are NVIDIA converts we do not have; ours are different levers under the same name |
| 2 | Side branches on a second stream | **Keep if measured**, demoted to rank 17 | Four of their five branches are already single stages here, which is better than two streams (section 1.6). What is left is the commit beside the draft and two small items, on the standalone launcher only. The tape overlaps them for free. Exact | Whether two HIP streams overlap on Windows at all. The 0 to 4% is an upper bound from the 4090's commit time. Their "few percent" was never measured either |
| 3 | Hadamard-rotated K and V before 4-bit KV | **Keep if measured**, for the 1M opt-in mode only | Pure arithmetic, no extra bytes, 0.03% more work. Gate A holds inside the mode. It is lossy against the reference, so it needs Gate B and cannot use reference snapshots. It adds a fourth KV mode to test | qwengine gives no quality number for it. Our K rows are already RMS-normed and scaled per block of 32, so there may be few outliers left to spread; V is raw and may gain more. No measurement exists on this model. If the offline row error does not drop, it is dropped before any kernel work |
| 4a | Verify-width cost model | **Keep if measured**, small | The trim itself is already in the reference. Only the threshold's source is new. We freeze the table; their online learning is not taken (rule K16). Likely nothing on HumanEval, where 7.17 of 8 are accepted; some gain on chat, which is not a floor | The chat figure rests on an assumed 2.5 of 8 and a guess at lost tokens. It overlaps technique 5; only one of them should be built |
| 4b | Cross-request suffix ring | **Demote: not planned** (technique 28) | Our in-context lookup covers what a chat repeats. The ring pays only on regenerated or cross-session text, which no suite has. It invites the benchmark trap that produces their 1,618. It is a timing side channel between clients | No session logs to measure on. The owner may still ask for it; the labels are ready (rule K15) |
| 5 | Draft-vocabulary supplement | **Keep if measured** (technique 26) | Nearly free: 0.86 MB per draft. Proposals only. It merges with the shortlist head and may let the head shrink | How often a target id is past 98,304 and in the context. C18 was planned for this and has not run. On code the share may be near zero |
| 6 | Demand-paged KV | **Keep if measured**, last | No floor moves. It helps the desktop share the card when the context is short. It adds a way to fail in the middle of a request, which the design turns into a clean refusal | Whether the Windows HIP SDK has the calls. The 2 MiB granularity and the cost of a growth step are guesses |
| 7 | GDN deferred fold | **Already ours** (rule K5). Two details kept | One column function and a device-side count are cheap and make exactness structural | None. It is our own design; the review found no detail that changes its numbers |
| - | Single-block fused GR norm and down | **Drop** | Our split reductions do the same without recomputing the norm | |
| - | PLE gather behind a GPU spin | **Drop theirs** | Technique 3 is the bounded form | |
| - | GDN prefill: shared prepare, cache-sized stripes | **Keep if measured**, Phase 2 | Halves two Gram products per chunk. Prefill only | The chunk chain is 3 to 9 ms of a 2K prefill by our own estimate; the share that the prepare takes is not known |
| - | DMTP drafter; relaxed speculation; 4-bit activations; width-dependent kernels | **Drop** | Unverifiable or unlicensed; lossy; lossy; breaks Gate A | |
| - | Byte-permute decode | **Drop as assembly; keep the register table** | Technique 22 | Whether any builtin emits a variable permute |

**In one line.** The useful thing qwengine teaches is a measure, not a kernel: look at time above bytes per stage. Of the mechanisms, one was ours already, one is mostly ours already, one is not worth planning, and four wait on a collector. None is adopted on qwengine's word.

## 4. Windows and the display

The display is on the XTX. Rules that never bend: no kernel over 250 ms; `TdrDelay` and every other registry or driver setting stay untouched.

| Risk | What happens | Design answer | Measured by |
|---|---|---|---|
| TDR | A submission over 2 s resets the device | 250 ms hard limit; tape waits bounded at 20 ms of device time without progress | R1b, R7 |
| Display frames | A long kernel may hold composition until it ends. Mid-kernel preemption on this driver is unknown | One round per launch (about 9 ms, under one 60 Hz frame). Longer launches only up to the measured safe length. The test must run with a window animating or a video playing at the display's refresh; on a static desktop it passes by itself (Neon) | C4 |
| 2K prefill as one kernel | At 8,000 tok/s a 2,048-token chunk is 256 ms: over the limit | Prefill runs as several queued launches per chunk, split by layer group, each under the C4 length. The queue is flushed between layer groups, so WDDM cannot merge them into one submission over 250 ms (Neon). No sync between them | R7, C4 |
| Helper thread preempted | One 15.6 ms scheduler tick idles every workgroup at the PLE stage; the GPU clock drops | Helper spins on its own core at raised priority through Win32 calls only. The 20 ms bound means no abort. If p99.9 misses 120 us, technique 3 is dropped and the parent's two syncs stay | C3 |
| Host-table paging | The 10.73 GiB PLE table is an unpinned file mapping. A hard fault in a row gather is a disk read inside the mailbox wait. On an idle 32 GB machine Windows keeps the whole file in standby memory and hides this (Neon) | Prefetch the mapping at load; keep the engine's row cache; pin only under the parent's R3b conditions. The test holds RAM back so the table competes for memory. Faults are counted, not assumed away | C3 |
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
| CUDA layout at 1M, INT4 | 21.41 to 22.26 | Low: measured, 3090, older build. High: the current build's fixed part (16.31) plus 5.95. The high figure carries windows to 128, chunk 2,048 and the full draft head, which the engine shrinks above 262,144 tokens, so it is an upper bound. The 0.85 GiB between the two fixed parts is not explained from the code (Neon, critical 8) |
| Embedding to mapped host memory (`force_embed_uva`; parent 9.4) | -0.95 | Needs R3a |
| Reference path at 1M | 20.46 to 21.31 | Derived |
| Fast path extras | +0.14 to +0.43 | HIP runtime 0.1 to 0.3 (assumed); rule K10's slot buffer 0.03 to 0.125; rule K5's layer-0 buffer and pending rows 0.005; hand-off scratch 0, since it is reused in place |
| Fast path at 1M, INT4 (opt-in) | 20.6 to 21.7 | Derived |
| Fast path at 512K, INT8 (default) | 20.1 to 21.3 | 0.48 GiB less KV |
| Without mapped host memory | +0.95 | Derived |
| If R9 brings in MTP (`blk.40`) | +0.53 | Neon; then techniques 5, 11, 17 and 19 do not apply and technique 2 must be re-checked against `blk.40`'s inputs |
| Usable | 21.5 to 22.5 | Assumed |

- **Totals compared.** Revision 1: 20.9. Neon: 21.03 to 21.14. Revision 3: 20.5 to 20.9, which used the low anchor alone and left out the itemised extras. This revision: 20.6 to 21.7 at 1M and 20.1 to 21.3 for the default. Spare at 1M: -0.2 to 1.9 GiB. Spare for the default: 0.2 to 2.4 GiB.
- **What settles it.** The AMD reference build prints its own VRAM at load (R6, R10): that replaces both anchors. C4b gives the usable figure.
- **The reference path can run 1M** when R3a passes. Gate A at 1M is then not fast path against itself only. Revision 1 said otherwise.
- **The draft head.** The 98,304-id head saves 0.165 GiB against the full one, if the older build carried the full head. Not known, not counted.
- **Tiering (technique 15)** is needed for a profile whose high figure does not fit under the measured threshold less the reserve: 21.3 GiB for the default, 21.7 for 1M.

**Owner's call, 2026-12-15 (parent spec).** KV precision is chosen per run. The default profile is 512K with INT8 KV: 524,288 x (10,880 + 330) B = 5.47 GiB, under the 5.95 GiB of 1M INT4. 1M with INT4 is opt-in. The default fits across the whole range above; 1M fits at the low anchor and is not shown at the high one.

**Revision 5.** Technique 24's `int4h` mode has the bytes of INT4: the totals above hold for it. If it ever matched INT8 on Gate B at 512K, running the 512K profile on it would free 524,288 x 5,120 B = 2.5 GiB (derived). That would be the owner's call; the default is not changed here. Technique 27 does not change any total: the full need must still fit at load. It changes only how much is held while the context is short.

**64-bit offsets.** Verified: each QSA layer has its own K and V buffer, 256 MiB each at 1M INT4, and the kernels index with `size_t`. Nothing wraps at 372K or 745K tokens. Rules for the fast path all the same:

- every KV, indexer and snapshot offset is `size_t` or `uint64_t`;
- no merged arena above 4 GiB without its own test;
- snapshots at 1M are about 6 GiB, so file offsets are 64-bit;
- a host test computes offsets at position 1,048,575 in each KV mode, and the card reads back rows written at positions 0, 524,288 and 1,048,575 (C15).

**The paging threshold has no measurement yet.** This PC has no AMD GPU, and no public source gives the number. The only data point is qualitative: Strata fell to 8.8 to 15 tok/s on an XTX with experts not fully resident. Collector C4b measures it:

- allocate in 256 MiB steps from 19 to 23.5 GiB of total card usage;
- at each step, stream every slab held so far, one whole slab per launch, three times, and keep each slab's best rate. Reading all slabs leaves no slab idle for WDDM to evict first, 256 MiB is past the 96 MiB cache, and the best of three removes compositor jitter (Neon: a 64 MiB read is about 80 us and trips on jitter);
- record the DXGI budget and usage (`QueryVideoMemoryInfo`) at each step, for the adapter matched by LUID;
- run once on an idle desktop and once with a browser and a 4K video;
- the threshold is the last step before any slab falls under half of its first rate, an allocation fails, or usage passes the budget. Paging costs a factor of ten or more, so one half separates it from noise.

Keep the all-VRAM plan for the default profile when threshold minus 1,024 MiB is at least 21.3 GiB (21,811 MiB), and for 1M when it is at least 21.7 GiB (22,221 MiB). These are the high figures, so a keep is safe; a drop is re-read against the measured fixed part before tiering is planned. The sweep goes past the reserve on purpose. The owner approved that with `--allow-overcommit` only, run last.

## 6. Verdict per floor metric

| Floor | Verdict | Reason | Revision 1 |
|---|---|---|---|
| HumanEval 780 | Reachable, thin | Base with fused stages: 825 to 910. Without them: 690 to 750. With techniques 3 and 4: about 850 to 1,000. Rests on 7.17 tokens per round holding on Heretic-v3 with the 98,304-id head (R9). ChatGPT and GLM derive the same envelope from the other side: verify must run within 1.68x to 1.76x of its byte time, and the 4090 itself runs at 1.72x to 1.83x of its own. ChatGPT's base case is 752 | Reachable, 703 to 944 base |
| Raw 178 | Reachable, thin at the low end | 2.98 to 3.19 ms of bytes at 57% to 77%: 179 to 258 tok/s. Fused: 223 to 234. With the plan's 418 stages at 4 us: 192 to 213. At qwengine's derived efficiency: 235 to 251, which needs 2.5 us stages and kernels at the stream rate (section 2). Rule K13 shows which kind falls short | 201 to 272 |
| Peak 1,230 | At risk | Bytes allow it (8.7 and 11.0 ms against 13.55 and 20.31). Routed experts must run at 5.5 to 7.5 T MAC/s useful with 3.46 tokens per expert, against a byte bound of 7.9: 70% to 95% of it. One 16-column tile per expert is 298 G MAC of tile work for 64 G useful. Technique 16 is the candidate, with `sudot4` as its base; C19 settles it at 6.4 T MAC/s for 4 columns. Technique 21 can return over 1 ms at T=64 if C32 holds. GDN depth at T=64 is small by arithmetic (31 M MAC per token) and is measured in C14 | At risk |
| Prefill 12,069, exact | Not expected. Decided on day one | Eight models put it at 8,000 to 12,300; one, Carbon, reaches the floor, and only with three wins of which one is already in the baseline. Mythos gives 1 in 4. The int8 GEMM must reach 78.7 TFLOPS with its decode, and the QSA attention and GDN chunk kernels must fit in 25.5 ms per 2K chunk (C31, Phase 2). Without rules K1 to K3 expect 8,000 to 9,600; with them 9,500 to 11,600 | Out of reach |
| Prefill 12,069, lossy | Out of reach under the rules | Technique 14 needs 49% to 54% of peak and has a precedent of minus 4 problems against a margin of zero | Same |
| 1M context | Reachable at the low anchor, not shown at the high one | 20.6 to 21.7 GiB of 21.5 to 22.5. Subject to R3a, the AMD build's own printed VRAM and the measured threshold. Usable speed needs technique 7. It is the opt-in profile; the default, 512K INT8, needs 20.1 to 21.3 and fits | Fits at 20.9; reference could not run it |
| 148/164 | At risk | Zero margin. FP32 order alone moves a problem or two. Heretic-v3's own score is unknown | Same |
| Gate A | Holds | Techniques 1 to 13, 15 to 23 and 25 to 28 change no arithmetic or keep rule 2. Technique 24 is its own KV mode: Gate A holds inside it, and Gate B decides it. Technique 14 is prefill only. Integer primitives make the int8 products order-free, so kernel choice by token count is safe among them (rule K9). FP16 WMMA and dot2acc are not relied on for that until C23's card test passes. Selection is the exact top 512, a function of one query's scores (section 1.5) | Holds |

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
| Carbon | 11,800 to 12,300 with clock droop | "barely yes in theory"; the most optimistic. Its own range was 11,770 to 12,340, resting on three wins (its #6, #7, #8); #8 is already in the baseline, about 5 ms |

The spread is 8,000 to 12,300. The models agree on the cause: the floor is 33.4 T MAC/s blended, 54% of WMMA peak. If non-GEMM work is 10% to 15% of prefill time, the GEMMs alone must run at 37.1 to 39.3 T MAC/s, 60% to 64% of peak, while decoding 3-bit weights. Derived. Revision 3's 75 TFLOPS bar meets the floor only at 10%; at 15% it gives 11,507 (Neon, important 2). No measurement of the non-GEMM share exists, here or on the 4090, so the bar is set for 15%.

**Day-one go or no-go.** Four microbenchmarks, all model-free, run in the first home session. The first two decide whether the exact prefill floor stays a goal. The third decides rule K9. The fourth decides peak.

| Test | Bar | Meaning | Collector |
|---|---|---|---|
| Register-only FP16 WMMA, sustained for 3 s | at least 92.6 TFLOPS | 92.6 is 78.7 / 0.85: below it a GEMM at 85% of the register rate still misses. Mythos's 105 assumed 2.5 GHz. Under sustained load the card may hold 2.1 to 2.3 GHz, a peak of 103 to 113, so 105 could stop a card that can do it (Neon, important 3). 105 is still recorded | R5, C20 |
| IQ3_XXS-fed compressed-operand GEMM, int8 form, sustained for 3 s | go at 78.7 TFLOPS; stop under 68 | 78.7 with 15% non-GEMM time is the floor. 74.3 to 78.7 meets it only if C31 shows 10%. 68 gives 10,430 at 15%. Between the lines the floor is restated to the measured rate | C21 |
| Primitive equality on the card | zero differing bits in 1,048,576 outputs, per primitive | Decides which primitives rule K9 may mix. Not a prefill gate | C23 |
| Few-column kernel | best exact primitive at 6.4 T MAC/s useful with 4 columns | Decides peak. It does not decide prefill: at 2K each expert averages 64 tokens, four full tiles. Revision 3 said it decides "the ragged 41%"; that share includes the full-width shared expert, and routed experts are 36.4% (Neon) | C19 |

- The first two pass: exact 12,069 stays a stretch goal and Phase 2 builds rules K1 to K3 first, then the two non-GEMM kernels against C31's budget.
- The first or the second fails: the exact prefill floor is restated to the measured rate, and the owner decides. No lossy arm is taken to close the gap; technique 14's verdict is unchanged.
- Every exact technique still moves prefill by single percents: elision 2.5% to 3%, fused epilogues about 3.5%, the LDS-held intermediate 1.84%. The rate of the GEMM kernel is what decides.

## 7. Collectors to add

C1 to C18 are from revision 2. C19 to C30 follow the table. The revised collectors plan builds the model-free ones now.

| # | Measurement | How | Keep or kill number | Decides |
|---|---|---|---|---|
| C1 | Stage cost on Windows | Synthetic tape, same bytes in 480 and in 240 stages; narrow-stage time | Keep the 6-stage plan at 5 us or less per stage; restate the decode floors above 8 us | Technique 1; the HumanEval and raw verdicts |
| C2 | R12 at real occupancy | R12 part 2 with 28 KiB tasks at 192 workgroups beside the planned 60 KiB at 96; resident count reported | 25% less wall time at 192 | Technique 4, own-tile form |
| C3 | Mailbox on a real table | R1m: the 10.73 GiB table unpinned and prefetched, 128 gathers of 72 B per step over the whole table, RAM held back, desktop load; the reply copied by a whole workgroup; every workgroup checks the copy; gather-time histogram; page faults | Lateness past a 110 us cover: p99 under 100 us and p99.9 under 120 us; zero stale reads, zero aborts | Technique 3; whether R3b is needed |
| C4 | Frame pacing against kernel length | Kernels of 8, 16, 33, 50, 100 and 150 ms back to back for 60 s each, with a window animating or a video at the display's refresh; dropped and late frames from `DwmGetCompositionTimingInfo`; queued launches flushed between groups | Longest length with zero added dropped frames | Launch length; prefill split |
| C4b | WDDM paging threshold | Section 5 | Threshold minus 1,024 MiB at least 21,811 MiB (default profile) and 22,221 MiB (1M) | The memory plan; technique 15 |
| C5 | Per-node expert ids in the tree log | `tree.jsonl` gains each node's 8 routed ids per layer (2,560 bytes per round); analyser simulates union-priced trees | 3% more tokens per millisecond on code or chat | Technique 5 |
| C6 | Prediction carry, offline | Analyser only: score a hint built from `verify` past the first rejection | 2% more accepted length on code | Technique 9 |
| C7 | Block-2 accepted length | A draft-only second pass after fully confident blocks, logged, not verified | The inequality in technique 11 | Technique 11 |
| C8 | `HW_REG_HW_ID1` layout | CI: whether `__builtin_amdgcn_s_getreg` exists, reported by a device word. Home: the raw value per workgroup over 1,000 launches; which bits vary, in which runs, with how many distinct values each | Ids readable and the same set in the first and last 100 launches. The bit layout is read from the report; no source here gives it | The affinity part of technique 6 |
| C9 | Priority ping-pong | CI: whether `__builtin_amdgcn_s_setprio` exists (Task 42). Home, Phase 2: 2, 3 and 4 waves per SIMD at 96, 128 and 192 VGPRs, with and without priority, streamed IU8 GEMM | 10% more T MAC/s than the best shape without priority | Technique 8 |
| C10 | Nontemporal load behaviour | CI: the set of `glc`, `slc`, `dlc` on the vector loads of the test kernel. Home: 2.4 GiB of weights, then 60 MiB of state read and written and 20 MiB of KV read, normal against nontemporal weights | No bit: out. Else the state step 1.3x faster and the weight stream no more than 3% slower | Technique 10 against technique 4's touch form |
| C11 | IU4 nibble pairing and rate | Probe: does nibble p of A meet nibble p of B. If both operands pack K the same way the order inside K cannot matter and cannot be seen. IU4 against IU8 TOPS at the sustained clock | Pairing documented; IU4 at 1.6x IU8 or better in registers | Techniques 13 and 14 |
| C12 | Threshold carry under shifts | R11c with abrupt query changes; overflow rate of the 4,096 list | Second pass under 5%, overflow under 2% | Technique 7 |
| C13 | Elision across turns | Prefill, decode, second prefill, with and without elision | Hashes and logits equal | Technique 2 |
| C14 | GDN rank-1 tree exactness, and recurrence time | Host test: rank-1 tree evaluation against the row-sequential rule on random 16-node trees, FP32, bit compare. Selftest: recurrence stage time at T = 8, 32, 64 | Any differing bit keeps T9 killed (expected). Over 1.0 ms per round at T=64 means a chunked form is needed for peak | T9; the peak verdict |
| C15 | 1M addressing | Host offset test at position 1,048,575; snapshot section over 4 GiB round trip; on-card read-back at three positions | All equal | 1M |
| C16 | Tensor bytes by class and type | Analyser over the `check-model` listing: dense bytes at file width, lm_head type, router type | Dense at file width recorded; replaces the assumed 2.03 GB | Sections 2 and 5 |
| C17 | Magnitude 62 in real weights | Host count over the expert tensors of the IQ3_XXS file | Share recorded; over 10% raises technique 14's risk | Technique 14 |
| C18 | Draft vocabulary misses | Analyser: rounds where the target's token id is outside the 98,304-id head | Under 1% of rounds keeps the compact head; else the full head (+0.165 GiB) | HumanEval verdict; 1M total |

Added in revision 3 and corrected in revision 4; C31 to C33 are new. The collectors plan, revision 3, has one row per collector saying which task builds it or why it waits.

| # | Measurement | How | Keep or kill number | Decides |
|---|---|---|---|---|
| C19 | Few-column kernel rate | Home: 1, 2, 4 and 8 columns on a streamed IQ3_XXS slab with random index bytes: `sudot4` with in-register decode, `sudot4` from a 16 KiB pre-signed LDS table, dot2acc chains; against the IU8 tile at 4 and 8 live columns; results equal to the host integer form. CI: whether `__builtin_amdgcn_fdot2` exists; the pair count is recorded | Keep the kernel: best exact primitive at 6.4 T MAC/s useful with 4 columns. Keep the table: 10% over in-register decode. Keep dot2acc: 15% over the best `sudot4` form and bit-exact on integers | Technique 16; peak; DeepSeek's VOPD question |
| C20 | Register-only FP16 WMMA | R5's kernel run back to back for 3 s; the median of the last second | At least 92.6 TFLOPS. 105 is recorded | Exact prefill |
| C21 | Compressed-operand IQ3_XXS GEMM rate | 8,192 rows by K = 2,048 per launch, 64 and 16 tokens through a shuffled token list, activations in LDS by K-slice, weights decoded into registers, sustained for 3 s. Three forms: int8 (rule K1's default), FP16 folded, FP16 from a 16 MiB ring; each checked against the host | Int8 form: go at 78.7 TFLOPS; 74.3 only with C31 at 10%; stop under 68. The FP16 arm earns a Gate B run at 1.10x the int8 form; the ring at 1.10x the FP16 form | Exact prefill; rules K1 and K2; technique 14 |
| C22 | Hand-off | 10^7 hand-offs between workgroup pairs, with a reader acknowledgement so a writer cannot lap a reader. Four modes: in place with per-word atomics; in place with one acquire then plain loads; in place with plain loads and no acquire (the control); fresh blocks with plain loads and no acquire | Keep rule K7's form: zero stale reads behind the acquire, the control does show stale reads, and it is at least 1.10x faster per hand-off than atomics. A control with zero stale reads means the test is blind: no verdict. Fresh blocks: clean and 15% faster than the acquire form | Rule K7; technique 1 |
| C23 | Primitive exactness | Host (built): all 256 (scale, magnitude, sign) operands exact in FP16; the share of scaled FP16 weights that round. Card: 1,048,576 outputs on mixed-sign integers (full-scale same sign, full cancellation, one large and many small, permuted K order, sums near 2^21) through IU8 WMMA, `sudot4`, FP16 WMMA and dot2acc, against the host's int64 sum | A primitive joins rule K9's set with zero differing bits. IU8 WMMA or `sudot4` differing is a failed check | Rules K1 and K9; Gate A |
| C24 | VALU beside WMMA | Dropped in revision 4 | | |
| C25 | Expert address phases | Streams of expert-sized spans whose starts sit at one phase, at 16 spread phases, and at random phases within 4 KiB | Keep when spread or random beats the single phase by 5% and by twice the run-to-run noise. Revision 3's best-over-worst would also keep a layout that hurts | Technique 20 |
| C26 | Anchor hit rate | Offline, tree log: share of rounds whose (stop node, bonus token) pair is in the K best guesses, K = 1, 2, 4 | Keep at 0.30 on code or 0.50 on chat, K = 4 | Technique 17 |
| C27 | Shortlist loss | Offline, tree log and step trace: share of accepted draft tokens lost to a shortlist miss, the missed token and those after it in the round | Keep at 0.65% or less | Technique 19 |
| C28 | PQ-certified candidate fraction | Offline, from dumped indexer keys and queries: fraction of groups whose rounded-up bound reaches the query's 512th best score | Keep at 10% or less at about 250K | Technique 18 |
| C29 | IQ3_XXS index and sign entropy | Offline, from the GGUF: bits per weight of indices, signs and scales under an order-0 model | Kill entropy coding above 2.9 bits per weight | Qwen #4 |
| C30 | Top-512 rule overlap | Offline, from the dumped scores: the exact top 512 against the reference's bin rule of section 1.5, per query; the share of the reference's picks that come from its threshold bin | Median overlap of 90% or more: the [Call] stands as it is. Under 90%: the owner is told, and the needle test and Gate B at long context decide | Section 1.5; techniques 7 and 18 |
| C31 | Non-GEMM prefill time | Phase 2, with the first fast-path kernels: QSA attention at head dim 256 and the GDN chunk-64 kernel on a 2K chunk. No model-free form exists, because the kernels are the product | Together at most 25.5 ms per 2K chunk, 15% of 170. Above it the exact prefill floor is restated | Exact prefill; C21's line |
| C32 | KV-group union size | Offline, from the indexer dumps: distinct groups over 8 consecutive queries, as a share of 8 x 512 | Keep at 50% or less | Technique 21 |
| C33 | Dense tensor decode rates by type | Phase 2 (rule K11). R5's `sudot4` GEMV and IU8 stream figures stand in until then | None: the kernels are not optional | Raw 178 |

Added in revision 5. The Phase 2 plan, revision 3, builds C34, C35, C39 and the offline parts of C36 to C38 in Wave A. Every bar here is assumed.

| # | Measurement | How | Keep or kill number | Decides |
|---|---|---|---|---|
| C34 | Bytes and rate per stage | `fpk`: per kind at T = 1 and 8, the declared bytes, the stage time, the time of an empty stage on the same grid, and a plain stream over the same bytes. CI: whether a variable byte permute appears in the listing of a probe | Per kind, net rate over stream rate: 0.90 or more is fine; under 0.75 puts raw 178 at risk. A lever is kept at 5% more net rate and twice the noise, with equal bits | Rule K13; technique 22; the raw verdict |
| C35 | Two-stream overlap | Model-free. Two half-width streaming kernels on one stream, then on two with fork and join events; a one-workgroup kernel beside a full-width one; the same through graph capture. Every launch under 250 ms | Keep at overlap 1.5x or more, the narrow kernel hidden to 80%, equal outputs, and 20 us or less per fork and join pair. The graph form is kept only if it also overlaps and is not slower per launch | Technique 23; whether rule K6 reaches the standalone launcher |
| C36 | Rotated 4-bit KV | Offline: K and V rows from a reference BF16-KV snapshot, quantised by the reference's rule with and without the rotation; relative RMS error per row, median and p99, for INT4, rotated INT4 and INT8. On the card, only after a keep: Gate B and `kv_err` as in technique 24 | Offline keep: rotated error at most 0.85 of plain for K or V, and worse for neither. Card keep: within 2 of INT8 per suite, at most 1 below INT4, every needle INT4 passes, median `kv_err` at most 0.9 of INT4's at 128K or more | Technique 24 |
| C37 | Round sizing | Offline, tree log and measured step times at T = 1 and 8 (linear between; assumed): replay the stop rule of technique 25 | Keep at 3% more tokens per millisecond on code or chat | Technique 25, against technique 5 |
| C38 | Draft row set | Offline, tree log and step trace: for S in 4,096, 32,768 and 98,304, with and without up to 512 context ids and the previous top 64: the lost share of accepted draft tokens, and the share the context rows recover | Context rows: recover 0.5% or more at S = 98,304. Smaller S: lost share of 0.65% or less. Replaces C18 and C27 | Technique 26 |
| C39 | HIP virtual memory on Windows | Model-free: reserve 6 GiB of addresses, map in 32 MiB steps, write and read a pattern across a boundary from a kernel, stream a mapped slab against a plain one, time each growth, free and read DXGI usage | Keep when the calls exist, the pattern is equal, the address is stable, the stream ratio is 0.97 or more, a growth step is under 20 ms at p99 and usage returns | Technique 27 |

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
- How `v_dot2acc_f32_f16` rounds: once, or after each product. C19 compares with two host models. Whether it is exact on integers is C23's question.
- Mythos's 2.07 TB/s operand rate and its 0.36 to 0.48 floor for non-WMMA time.
- Whether a line read in one launch can be served stale from L0 or GL1 in a later launch (C22).
- How far the exact top 512 is from the reference's bin rule on real scores (C30). The rule itself is decided (section 1.5).
- PEARL, FR-Spec, VocabTrim, Marlin and ExLlamaV2 layouts: named in the outside lists, not fetched.
- Settled in revision 4: the step trace carries the top 64 for every verify node (`csrc/engine_iq.cu:836-848`).
- The GGUF tensor types of the IQ3_XXS track are still not in the repo; C29 and C16 read the file at home.

Added in revision 4:

- Whether FP16 WMMA and dot2acc give exact integer sums on gfx1100. Neon says FP16 WMMA does not and calls that measured; Neon has no card and neither does this PC. C23 decides.
- Which cache-policy bit keeps a load out of the Infinity Cache (`dlc` by Neon and by memory of Mesa), and whether `__builtin_nontemporal_load` sets any bit on gfx1100 (C10).
- Whether `__has_builtin` is 0 for amdgcn builtins in HIP's host pass. From memory of clang it is. The plan's probes do not depend on it either way.
- Navi 31's cache sizes and shader-array count; the `HW_REG_HW_ID1` register number (23, from memory of LLVM) and its bit layout.
- The 0.85 GiB between the two builds' fixed VRAM parts (section 5).
- Carbon's overlap of 65% to 85% between verify nodes' groups (C32), its padding percentages for token tiles, and its prefill range.
- The share of prefill time outside GEMMs. No measurement exists (C31).
- That HumanEval prompts never pass position 2,051.
- The non-product time at T=64 (4.4 to 7.5 ms), which sets the routed-expert rate peak needs.

Added in revision 5:

- qwengine's speeds. None has a log. The 680 GB/s and the 67% are our arithmetic from its README and its shapes.
- This engine's 47% on the 4090: derived from the parent's byte count, not measured.
- Whether two HIP streams overlap on the Windows SDK, and what a fork and join pair costs (C35).
- Whether the Windows HIP SDK has the virtual memory calls for gfx1100, their granularity and their cost (C39). The attribute name in our review is from memory.
- Whether the compiler emits a variable byte permute without assembly (C34's probe).
- How the built `fp_dec_blk` reads its 16-entry tables today. Not read for this revision; technique 22's register table is judged against whatever it does.
- Any quality gain from rotating K and V on this model. qwengine states none (C36).
- Whether the tree log carries each node's path probability. The analyser rebuilds trees from the candidate rows, so C37 does not depend on it.
- How the engine drafts in sampling mode. Not read. Technique 25 is greedy only for that reason.
- The share of round-ending misses that are context tokens past id 98,304 (C38).
- Chat's 2.5 accepted of 8, used in technique 25 as in technique 5: assumed, as before.
- The prior art named for rotation (QuIP#, QuaRot): from memory, not fetched.

## 9. Review dispositions

Neon's review of revision 3 had no code access. Each finding was checked. Fixed in place and not listed here: critical 1, 3, 4, 5, 6 and 8; important 1 to 12; every arithmetic minor (96.3 B, 5.37 GB, 1.84%, 36.4%, 346 MB, the shortlist saving, technique 17's effort, C24, the MTP note). The rest:

- **Critical 2, "FP16 WMMA is not bit-equal, measured":** not accepted as a fact. Nobody in this project has run it on a card. It is now a strict test (C23), and the design no longer rests on the answer: the int8 form uses IU8 WMMA and `sudot4`.
- **Critical 7, "silently reverses L1":** right that revision 3 reversed it. The reversal is undone, not kept (section 1.5, [Call]). So the two gaps Neon found in the bin-rule proof no longer apply; they are recorded in section 1.5 for the fallback.
- **Critical 7, "rule 2 is not mandated for indexer dots":** wrong for the parent, which asks for one fixed order per product (`2026-12-14-amd-7900xtx-port-design.md:164`). It is now also spelled out under technique 7.
- **Critical 8, "the gap between the anchors is not shown to be scratch":** right, and it could not be shown here either. The plan now carries both anchors as a range.
- **Important 13, "fused argmax and top-64 is a missing win":** half wrong. The greedy path is already fused in the reference (`csrc/engine_iq.cu:4401-4435`); only sampling writes logits (`:4385-4398`). Kept as rule K12 with no gain claimed. The sizes are MB, not MiB.
- **Minor, "settled facts marked assumed":** left as assumed. Neon gives no source and none is on this PC. The two builtins are settled by the CI probes, not by a claim.
- **Minor, "check where the d scales live":** they are inside the 98 B block (`csrc/kernels_iq_w4.cuh:68-73`). The 96.3 B average comes from the track mixing types (`:76`).
- **Important 8, uniform gathers in C3 are unrealistic** (also in Neon's plan review): partly wrong. PLE rows are hashed from the token and its two predecessors (`csrc/ple_table_iq.hpp:208-232`), so gathers for new n-grams do spread over the whole table. The standby-memory point is right and is fixed.

Carbon: #4, #5, #6 and its tile step, #7 and #1 are folded in as technique 16's table form, technique 21, rule K2's measured alternative with technique 6's step-16 tiles, a Phase 2 option in the parked table, and a note in technique 6. #2, #3 and #8 are duplicates.

## Sources

- Fable revision 1 of this file (git history), with its source list: Fate, HOBBIT, Speculating Experts, MoE-CORE, PreScope, arXiv 2504.06319, PRESERVE, DFlash, DFlare, D2SD, PipeSpec, AMUSD, AWE, MSD, COMET, LiquidGEMM, SwiftKV, POP, RidgeFill, exact MIPS (arXiv 1706.01449), L2S, arXiv 2608.27460, arXiv 2603.15854, Dr. Top-k, GPUOpen WMMA on RDNA 3, GPUfs. Search summaries only.
- Neon's review and Neon's list: `docs/superpowers/research/2026-12-15-neon-review-of-novel-techniques.md`, `docs/superpowers/research/2026-12-15-neon-novel-techniques.md`. Neon's review of revision 3: `docs/superpowers/research/2026-12-15-neon-review-techniques-r3.md`. Carbon: `docs/superpowers/research/2026-12-15-carbon-novel-techniques.md` and `-raw.md`.
- Revision 3's outside lists: `docs/superpowers/research/2026-12-15-deepseek-novel-techniques.md`, `-chatgpt-`, `-glm-`, `-qwen-`, `-grok-`, `-mythos-novel-techniques.md` in the same directory.
- SoloSpec: `docs/superpowers/research/2026-12-15-solospec-notes.md` (https://nvlabs.github.io/SoloSpec/downloads/SoloSpec.pdf, MIT).
- Prior art: `docs/superpowers/research/2026-12-14-gfx1100-prior-art.md`.
- qwengine (https://github.com/satellitedown/qwengine, Apache-2.0), through our review only: `docs/superpowers/research/2026-12-17-qwengine-review.md`. Ideas credited; no code, header or table copied (owner, 2026-12-17).
- Collectors plan: `docs/superpowers/plans/2026-12-15-amd-phase1b-collectors.md`.
- Code: `csrc/model_format_iq.hpp`, `csrc/engine_iq.cu`, `csrc/kernels_iq_sm86.cuh`, `csrc/kernels_iq_w4.cuh`, `csrc/ggml_iq_common.cuh`, `csrc/ggml_iq_tables_host.hpp`; `csrc/amd/arith_host.hpp` and `csrc/amd/selftest_amd.cpp` on branch `amd/p1b`.
- Logs: `benchmarks/multi_gpu/rtx4090/` (`full_run.log`, `iq_humaneval.txt`, `iq_large_edit_hybrid.txt`, `iq_pp2048_profile.txt`), `benchmarks/multi_gpu/rtx5070ti/`, `benchmarks/a2a_rtx3090_longtasks/pack_ud_iq4xs.log`, `benchmarks/rtx5090_prefill_w23/SUMMARY.md`, `docs/BENCHMARKS.md:255-262`.
