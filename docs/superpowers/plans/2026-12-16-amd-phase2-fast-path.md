# qwen4_fast on RX 7900 XTX: Phase 2 Fast Path Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the fresh RDNA3 engine path for `qwen4_fast_amd.exe` that is meant to reach the RTX 4090 floor, in an order that never waits for an unmeasured result.

**Revision 2 of this plan, 2026-12-16.** It answers Neon's review of revision 1 (`docs/superpowers/research/2026-12-16-neon-review-phase2-plan.md`: 11 critical, 15 important, 6 minor). Every finding was checked against the code or worked through. "Review dispositions" at the end lists what was rejected or narrowed.

**Revision 3, 2026-12-17.** It adds the useful ideas of the open-source engine qwengine as our own designs, from the spec's revision 5 (techniques 22 to 28, rules K13 to K16, collectors C34 to C39, and its section 3C, which is the review).

- **[Owner, 2026-12-17]** "Re-implement ideas, add to design/plan. Let's not copy any code." qwengine's code is a source of ideas only. No task below may copy, port or paste qwengine code, headers or tables, and no implementer needs to open its repository. Each task is written from our own design, so no Apache NOTICE is needed.
- **New in Wave A:** Tasks 72, 73 and 74 (measures and model-free collectors). Decisions 13 to 15. One more shared step in the stage tasks.
- **New in Wave B:** rows B28 to B34. B3, B9 and B18 are amended.
- **Building is paused until the owner's first home run** (owner, 2026-12-16). Every task not built is written to be built at home, where host C++ runs.

| Tasks | State (from the ledger) |
|---|---|
| 47, 47a, 48, 48a, 58, 59, 60, 61, 63 | Built and merged in `amd/p2` (`2400265`), CI green. Text below is the brief they were built from; the task reports hold what differs |
| 49 | Built and merged. One host test is red on g++ and MSVC: `test_exp_and_sincos_are_close_and_fixed` (pinned bits came from an emulation). It is fixed first at home |
| 50 to 57, 62, 64 to 67, 69, 71 | Not built. Build from this text |
| 72, 73, 74 | New in revision 3. Not built |
| 68, 70 | Dropped. Prefill MoE and prefill QSA run through the decode kinds (decision 6) |

The ledger is `.superpowers/sdd/2026-12-16-amd-phase2-fast-path/progress.md`. Signatures of built code are in `task-47-report.md` and `task-48-report.md` there.

**Architecture:** The fast path is a mode of the AMD build (`--amd-path fast`), not a new binary. It reuses the engine's host side and its persistent state buffers, and brings its own weight layout, scratch and kernels under `csrc/amd/fast/`. Every stage is a `__device__` workgroup body with a thin `__global__` wrapper. A host-built stage list (the program) drives them. Wave A runs the program with one launch per stage (the parent's D1(b)). Wave B adds the one-launch tape (D1(c)) over the same bodies and the same program if R1b passes.

**Tech Stack:** C++17, HIP (ROCm 7.x, gfx1100, wave32), `sudot4` and IU8 WMMA builtins, Python 3.13 stdlib, GitHub Actions (`amd.yml`).

**Spec:** `docs/superpowers/specs/2026-12-15-amd-novel-techniques.md`, revision 5 (rules K1 to K16 in 3A, section 3B, the qwengine review in 3C, the [Call]s in 1.5, K1 and K5, verdicts in 6, collectors in 7). Parent: `docs/superpowers/specs/2026-12-14-amd-7900xtx-port-design.md` (floor in 2, rules 1 to 6 in 6.2, tolerances in 10.1, Gate B in 10.2, KV decision in 9). Verdict names: `docs/superpowers/plans/2026-12-15-amd-phase1b-collectors.md`, Task 45. Repo rules: `AGENTS.md` section 7.

**Base:** branch `amd/p1b` at `9766ca2` (collectors, CI green). Integration branch `amd/p2`. One branch per task, `amd/p2-t<N>`. Engine edits are anchored by function name, not line number: the numbers move after Task 62. Fixes made on `amd/p1b` after day one are merged into `amd/p2` before the M1 home runs. Never push to `main`. This document lives on `amd/7900xtx-design`.

## Waves and milestones

- **Wave A (Tasks 47 to 74): build first.** Every outcome of the home and day-one runs needs these, or they are collectors that need no fast-path kernel. No task reads a measured number.
- **Wave B: waits.** Each row of the decision table names the verdict that picks it.
- **M1:** one token through all 40 layers on the fast path, from a reference snapshot, inside the trace tolerances. After Task 63.
- **M2:** speculative rounds. Gate A inside the fast path. After Task 67.
- **M3:** prefill, the full Gate A board, Gate B, head-to-head run 1. After Task 71.
- **Wave A's launcher is the correctness harness.** It pays one Windows launch per stage, about 466 per round. Its speed is reported, not expected to meet the round floor. The tape (B1) is the speed harness.

## Where each step is verified

- **local:** this laptop. `python -m unittest tests.<module> -v`. It compiles host C++ but cannot run it.
- **CI:** `amd.yml` on every `amd/**` branch. `host-cpp` builds and runs each `tests/amd/test_*.cpp` on g++ and cl. `hip-selftest` builds `selftest_amd`, enforces zero scratch on every `k_amd_*` and greps `k_amd_fp_` in its spill report (built, Task 47). `hip-linux` builds the engine and runs `tests/amd/test_engine_flags.sh`; from Task 62 its spill report is grepped for `k_amd_fp_` too. `python` runs the unit tests.
- **home:** the owner runs one `python -m tools.amd.run <subcommand>` and sends the directory back.
- **Reviews:** Gemini, one code review per milestone group (M1, M2, M3). CI is the gate between them.

## Global Constraints

- The floor (parent, goal 0): HumanEval DFlash2 780 tok/s; raw 178; peak 1,230; prefill 2K 12,069; 1M context with 4-bit KV; 148/164; Gate A 164/164. In this card's units: a round in 9.20 ms at 7.174 tokens; 5.62 ms per raw token; bursts of 32 and 64 in 13.55 and 20.31 ms; 2,048 tokens in 0.170 s.
- Gate A is token-exact inside the fast path. Gate B: within 2 problems of the reference on each suite, INT4 KV within 2 of INT8, needle at 256K and 512K, and 148/164 on the IQ3_XXS track.
- The default profile is 512K with INT8 KV. 1M with INT4 is opt-in. A profile that does not fit the loaded model is never chosen silently (decision 8).
- gfx1100 only. No hand-written assembly; builtins are fine. No driver or registry change. "No kernel may run longer than 250 ms."
- Every edit to an existing `csrc/` file is inside `#ifdef Q4_AMD_HIP`. `python -m unittest tests.test_nvidia_isolation` stays OK and its baseline is not regenerated. `csrc/engine.cu`, `csrc/metal/`, `ci.yml` and `build-release.yml` are never edited.
- New kernels are named `k_amd_fp_*` and show zero scratch. Decode kernels (`W = 8`) report their VGPR count; the target is 96 or fewer, reported, not enforced.
- Device flags are those of `AGENTS.md` build command 6, unchanged. A `__shared__` array is never declared after a union body.
- Rule 5: arithmetic lives in `Q4AMD_FN` inline functions that compile as host C++. Each stage also has a plain host reference, `fp_ref_<kind>`.
- Rule 2: a token's result does not depend on the batch. One fixed order per product and per reduction, at every window size, in every slot.
- No BLAS on the fast path. The fast path never calls `matmul_iq`.
- Grids come from the kind's contract (`fp_grid`) or from `occ_grid`, never from `multiProcessorCount` alone. A stage's LDS is at most 28 KiB per workgroup.
- `pass` is correctness only. One exception: a launch over 250 ms fails. A missed rate is a result, reported with its log.
- No number from CI is a performance result. Only saved home logs under `benchmarks/a2a_rx7900xtx_heretic_v3/` are quoted.
- Python is stdlib only. Code comments are one line. Commit messages are plain, no attribution lines.
- Network: `127.0.0.1` only. Never contact 172.27.48.154. No ping or scan.
- qwengine is a source of ideas only (owner, 2026-12-17). No code, header or table of it is copied, ported or pasted. Nobody fetches its repository for a task here.
- A proposal source that remembers an earlier request is off by default and is named in every result line (rule K15). What is drafted never depends on a clock (rule K16).

## Design decisions this plan settles

**1. Where the fast path lives.** A start-up flag, `--amd-path ref|fast`, default `ref`. The parent's goal 7 asks for one executable and 6.2 asks for one weight layout per process; the flag gives both. `--caps` gains the token `fast`. With `fast`:

- Host code is shared as it is: GGUF reading, PLE rows, the nospec and speculative loops, sampling, the stdin protocol, trace and snapshot writers.
- Persistent state stays in the engine's own buffers (the 13 sections of `AMD_SECS`). Fast kernels read and write them in place. So snapshots, `amd_parts` and `prefix_cache.cuh` work unchanged (rule 1).
- Weights go through the fast loader into the fast layout (decision 9). The reference repack, the reference scratch and the 288 MiB FP32 BLAS scratch are not allocated. Every expert is in VRAM; there are no cold experts on the fast path.
- The seam functions dispatch to `q4amd::fp::FastPath`. In fast mode `matmul_iq` stops the process with the tensor name, so a seam hole cannot pass a gate silently.
- KV modes 1 (INT8) and 2 (INT4) only. `--kv bf16` with `fast` is an argument error.

**2. Values follow the reference; sum orders and bit-exact maths are the fast path's own.**

- Each stage computes what the reference computes: BF16 `hyper` and `mixed`, FP32 product outputs, Q8_1 activations (int8 in blocks of 32, one scale each) with the reference's scale formula, the same BF16 rounding points. Each task names the reference kernels it mirrors; the implementer reads them for the element formulas.
- **Host and device give the same bits.** The fast path calls no `rsqrtf`, no `expf`, no `sincosf`. It uses `1.0f / sqrtf(x)` (correctly rounded under the build flags), `fmaf` written out, and three `Q4AMD_FN` functions built from plain FP32 and FP64 operations: `fp_exp_neg` (the engine's `exp_neg_bitexact_f32`, `csrc/kernels_iq_sm86.cuh:32`, copied as host C++), `fp_sincos` (RoPE: FP64 turn reduction as `rope_sincos_f64`, then a fixed polynomial) and `fp_rint`. So `fp_ref_<kind>` is an exact oracle and every `fpk` bound is 0.
- **Split reductions.** A norm or sum that crosses a producer's row tiles is never a stage of its own. The producer writes one partial per 32-row tile, which is a node of `fp_tree_sum`. The consumer finishes the tree in its prologue. Every consumer workgroup gets the same bits. Block-of-32 quantisation is done by the producer, whose row tiles are 32 rows.
- This keeps the 10.1 tolerances meaningful and protects the zero margin at 148.

**3. One product chain (rules K1, K9, K11).** For one token and one output row:

- the weight operand is the type's integer code; the activation is int8;
- each sub-block's integer sum is exact, so any exact primitive gives the same int32;
- then `acc = fmaf((float)sum, dw * xs, acc)`, sub-blocks in ascending order, `acc` starting at 0. Types with a minimum (Q4_K, Q5_K) follow it with `acc = fmaf((float)xsum, -(mw * xs), acc)`: `mw` is stored positive and the chain subtracts (built, `test_min_term_is_subtracted`).
- **No split-K in Wave A.** A row is one chain over all its columns, at every T. Q8_0 codes span [-128, 127]; both primitives are signed.

`iq3_row_int8` (built) is this chain for IQ3_XXS. Two bodies implement it: `c8` (`sudot4`, C columns sharing one decode, C in {1, 2, 4, 8}; T rounds up and pad columns are never stored) for T up to 8, and `w16` (IU8 WMMA, tiles of 16 tokens, activations in LDS by K-slice, weights decoded into registers) for T of 9 and more, bursts and prefill alike. They may be mixed by token count because both give exact int32 sums. The type is a runtime switch per row tile over bodies specialised by `template <uint32_t TYPE>`. FP16 WMMA and dot2acc are not used until `primeq` says so (Wave B).

**4. Batch invariance by design (Gate A).**

- **Products:** decision 3.
- **Reductions:** one fixed tree per token, `fp_tree_sum(v, n)`. `n / 8` lanes each add 8 consecutive values in ascending order; then pairwise levels of adjacent lanes. `n` is padded with `+0.0f` to 8 times a power of two; the padding depends on `n` only. Inputs over 2,048 repeat the tree per 2,048 and add the parts in ascending order. Sizes in use: 128, 256, 2,048.
- **Routed experts:** rule K10. Each (token, router slot) output is one chain. Cells are added in slot order 0 to 7, then the shared expert.
- **Windows and trees:** every stage reads `FpStep`. Node `i` has `parent[i] < i` and `depth[i]`. Its **logical position** is `pos0 + depth[i]`: RoPE, the causal mask, the group index and the dense rule use it. Its **KV slot** is `pos0 + i`, so siblings never collide. An item at logical position `p >= pos0` is read from slot `pos0 + fp_anc(step, i, p - pos0)`. A chain has `depth[i] = i`. A node's result depends only on its ancestor path, so T=1, chains, trees and bursts share one code path. Speculative slots live inside the engine's KV buffers, as in the reference (`store_pos = base_pos + b`). A step with `pos0 + T > max_seq` stops the process; no slots are added past `max_seq`.
- **Attention:** the item list of a token is its selected groups in ascending order, 4 positions each, then the tail positions. It is cut into 16 splits of `ceil(n_items / 16)` items at every T, dense and sparse, decode and prefill. Split boundaries depend on that token's `n_items` only. `QSA_MERGE` joins the splits in ascending order.
- **Dense or sparse is decided per token.** A token with `n = (pos + 1) >> 2` complete groups and `n <= 512` uses groups 0 to n-1: that is the dense list (rule K8). `FpStep::sparse` only says that some token of the step has `n > 512`; it adds the scoring stages. A token below the line gets the same list either way, so a window crossing position 2,051 is exact on both sides. The engine does the same (`sparse = cur_pos + T > 2051`, and its selector lists every group when `valid_g <= 512`).
- **Groups completed inside a window or tree compete.** A token's candidates are every group `g < (pos + 1) >> 2`, as in the reference. `QSA_IN` builds the key of a group that ends at an in-step node from that node's ancestor path and `idx_tail`, with the committed formula, into `spec_gk[node]`. `QSA_SCORE` scores committed groups from the state and in-step groups from `spec_gk` through `fp_anc`. A verify step never writes `idx_k_grp`. So nospec, chain, tree and prefill give one token the same candidates and scores.
- **Selection:** the exact top 512 of that query's own scores, NaN last, ties to the lower index (the [Call] of spec 1.5). A score is integer dots per head, ReLU and scale per head, then `(h0 + h1) + (h2 + h3)`, as `idx_score` (built).
- **Lazy commit** (rule K5) moves the commit loop; it changes no operation (decision 10).
- Tested three ways: host invariance tests per stage (CI); `fpk` on the card; and `fast-invariance` at home, which replays the same tokens at windows 1, 2, 4, 8 and 16 in every slot and as trees.

**5. Fast against reference.** By snapshot replay, as the parent's 10.1 says. The reference writes snapshots and traces; the fast process loads a snapshot and follows the reference's input ids (`--amd-follow`), so a small-margin argmax cannot misalign the two traces. `tools.amd.trace compare` then applies the built tolerances: worst 0.05 and median 0.01 over the top-64 logits, same argmax where the reference margin is over 0.1. Above position 2,051 the arithmetic replay reads the reference's selection (`--amd-sel-from`), so the top-512 rule difference cannot fail it; the fast path's own rule is measured apart as `sel_overlap`. Then Gate B runs on the fast path itself.

**6. Prefill runs the decode kinds; only GDN has a chunk form.** A prefill chunk is a chain of B tokens that writes state. Dense products, MoE and QSA use the decode kinds with token segments and query tiles, so they are bit-equal to decode. Only `PF_GDN_PREP` and `PF_GDN_OUT` (the chunk-64 WY form) change an order. `fast-prefill` compares a chunked prefill with the same tokens teacher-forced one by one, and logs the drift against the reference's FP16 and BF16 prefill. Tuned prefill kernels are Wave B (B9).

**7. Stage plan: the real barriers.** A stage is a grid of independent workgroups. A barrier exists only where a workgroup needs a whole vector that other workgroups wrote.

| Kind | Mirrors in the reference | Writes |
|---|---|---|
| `EMBED` | `k_embed_widen_iq` | `hyp` [T, 8192], `hyp_ss` |
| `HC_DOWN` | finishes `hyp_ss` (`k_grouped_rmsnorm_2048_iq`), the `down_inj` product, `k_hc_down_silu_q8_inj` | `down` [T, 256], `inj` [T, 4], `hc_inv` [T, 4] |
| `HC_UP` | the `up` product, `k_hc_mix_finalize_q8`, `k_df_capture_tap_iq` | `mixed` and its Q8 [T, 2048], taps |
| `HC_CVEC` (only with `--cvec`) | the projection in `k_hc_combine_cvec_norm_q8` | `hyp`, `hyp_ss` |
| `PLE_KV`, `PLE_GATE`, `PLE_CONV` (layer 1) | `k_ple_lookup_iq` and the key and value products; `k_ple_gate_streams_iq`; `k_ple_dilated_conv_add_iq`, `k_ple_prev_commit_iq` | `ple_k`, `ple_v`; `ple_gv`, `ple_gvn`; `hyp`, `hyp_ss` |
| `GDN_IN` | `gdn_qkvz` and `gdn_ba` products | pre-conv `qkvz`, `ba` |
| `GDN_CORE` | `k_gdn_conv1d_silu_fast_iq` in its prologue, `k_gdn_recurrence_iq` | `core` [T, 4096], `core_ss`; state and window rows (decision 10) |
| `QSA_IN` | `attn_q`, `attn_k`, `attn_v`, `attn_idx_qk` products, `k_qsa_qkv_rope_store_kv_iq`, `k_qsa_idx_tail_commit` | `q`, `gate`; KV rows; `idx_q`; `spec_gk` |
| `QSA_SCORE`, `QSA_PICK` (sparse steps) | `k_qsa_idx_score_s8tc`, `k_qsa_idx_score_spec_tail_iq`; `k_qsa_topk_512grp_iq` (rule replaced by the exact top 512) | `scores`; `sel` [T, 512] |
| `QSA_ATT`, `QSA_MERGE` | `k_qsa_gqa8_f16tc_iq`; `k_qsa_splitkv_stage2_gate_q8` | `att_part`; `core` and its Q8 |
| `BLOCK_OUT` | `k_gdn_norm_gate_q8` in its prologue, the `gdn_out` or `attn_o` product, the combine of `k_hc_combine_cvec_norm_q8` | `hyp`, `hyp_ss` |
| `MOE_GATE` | `moe_router`, `k_router_topk8_1bar_iq`, `k_sh_gate_dot_f32`, shared gate and up, `k_swiglu_512_to_q8` | `ex_id`, `ex_w` [T, 8], `sh_gate`, `sh_act` Q8 |
| `MOE_GU` | `k_moe_gu_silu_q8_t1` and its grouped forms | `act` Q8 [T, 8, 512] |
| `MOE_OUT` | `k_moe_down_t1`, shared down, `k_moe_reduce8_shared_iq`, the combine | `hyp`, `hyp_ss` |
| `HEAD`, `HEAD_MERGE` | `launch_output_hc_and_lmhead`, `k_lmhead_packed_argmax` | `d_out_ids`; or logit rows |
| `DF_*`, `CM_*`, `PF_GDN_*` | Tasks 64, 65, 69 | |

- A GDN layer is `HC_DOWN, HC_UP, GDN_IN, GDN_CORE, BLOCK_OUT, HC_DOWN, HC_UP, MOE_GATE, MOE_GU, MOE_OUT`: 10 stages, and 10 is its true depth. Each stage needs a whole vector the one before it wrote.
- A QSA layer is `HC_DOWN, HC_UP, QSA_IN, [QSA_SCORE, QSA_PICK], QSA_ATT, QSA_MERGE, BLOCK_OUT`, then the same FFN half: 11 dense, 13 sparse.
- **Fusions taken, none re-reads weights:** RMSNorm and quantise into consumer prologues (split reductions); GDN conv and SiLU into `GDN_CORE`; GDN norm and gate into `BLOCK_OUT`; expert down, the slot sum, the shared expert and the HC combine into `MOE_OUT`, tiled by output rows. That last one removes the slot buffer: the intermediate is the quantised `act`, 5 KiB per token, as the reference's `d_moe_inter_q8`.
- **Narrow stages left:** `QSA_PICK` and `HEAD_MERGE` (one workgroup per token), `PLE_GATE` (four per token), `DF_SELECT` (one). They are listed, not hidden.
- **Query tiles.** Scores and attention partials are sized for `FP_SEL_Q = 64` queries. A step with more runs `[QSA_SCORE, QSA_PICK], QSA_ATT, QSA_MERGE` once per tile of 64.

**Expected counts** (no `--cvec`, T up to 64):

| Program | Stages |
|---|---|
| forward, dense | 1 `EMBED` + 3 PLE + 30 x 10 + 10 x 11 + 4 head = **418** |
| forward, sparse | 438 |
| T = 128 | +20 dense, +40 sparse (second query tile) |
| `--cvec` | +40 |
| draft | `DF_EMBED` + 5 x 8 + `DF_HEAD` + `DF_SELECT` = 43 |
| commit, lazy | `CM_CONV`, `CM_KV`, `CM_IDX`, `DF_CTX` x 2 = 5; a direct commit adds `CM_GDN` |
| HumanEval round | 43 + 418 + 5 = **466** |

The spec's 825 to 910 tok/s assumes 240 stages per pass; its unfused case has 480. At the spec's 4 us per stage, 418 is 0.71 ms more than 240 per pass. A T=8 round comes to 8.3 to 9.4 ms against 9.20 (763 to 864 tok/s); a raw token to 4.7 to 5.2 ms against 5.62. Derived from Caminus's Linux stage cost, not measured. See "Not settled", item 1.

**8. Memory: one plan, checked before any allocation.**

- **Scratch is sized at load** from `FpDims { max_t, pf_chunk, max_groups }`. Three classes: per-row buffers hold `max(max_t, pf_chunk)` rows; window buffers hold `max_t` rows; query-tile buffers hold 64 queries. `FP_MAX_T = 128` bounds only `FpStep::parent` and `depth`; a prefill chunk sets `FpStep::chain` and never reads them. `max_t` and `pf_chunk` are the engine's own choices (128 or 64; 2,048, 1,024 or 512, or `--pf-chunk`). About 0.5 GiB at the defaults (derived); `fp_plan` prints the exact figure.
- **The need is the whole load:** repacked weights, KV and its scales, indexer keys, the other state sections, scratch, the 16-row logit buffer, the I/O buffers, and `FP_RUNTIME_MIB = 300` for the HIP runtime (assumed).
- **The budget** is `min(HIP free, DXGI budget - DXGI usage) - 1,024 MiB`. The DXGI term is used where `QueryVideoMemoryInfo` answers (Windows); elsewhere it is HIP free alone.
- **KV choice** (`fp_kv_pick`). With `--kv`: that mode, or a refusal with the need printed. Without: INT8 when `max_seq <= 524,288` and the INT8 need fits; else INT4 when it fits; else a refusal that prints both needs. `max_seq` is never changed for the user. The line `[fast] kv=<mode> kv_reason=flag|default|fit` says which. So the owner's default holds wherever the model allows it, and the 4-bit UD-IQ4_XS file gets INT4 at 512K, not an out-of-memory.
- The reference path keeps its built default (`kv_mode_default`). Every scripted home run passes `--kv`.
- After load the engine prints the measured use beside the plan; `fast-smoke` fails when it is over the plan by more than 256 MiB.

**9. The fast weight layout: tile-major GGML blocks (rule K3).** Whole GGML blocks are moved, never bits inside one. Rows are cut into tiles of 16. Inside a tile, block column `b` holds the tile's rows one after another. A last tile with fewer rows is just shorter. Zero extra bytes for every shape. `fp_blk_at(W, row, b)` gives the address, and `fp_dec_blk` (built) decodes the block there. There is no second decoder, and `c8` and `w16` read the same layout. F32 and BF16 tensors stay row-major. Task 48a defines it, before Task 49 builds on it. Lane-order repacks inside a block are Wave B (B19).

**10. Lazy commit, concretely (rule K5).**

- `GDN_IN` writes pre-conv rows. In a step that does not write state they go to the per-layer `gdn_save` [30, max_t, 12288] and `ba_save`, as the reference's `d_gdn_qkvz_save`.
- `GDN_CORE` of a window with T up to 8 writes each node's post-conv k, v and raw beta and alpha to `win[1 - pend_buf]` ([2][30][8] rows, 3 MiB each).
- An accept of n up to 8 writes nothing. The host sets `pend_buf ^= 1`, `n_pending = n`, `pend_path[]`.
- The next pass's `GDN_CORE`, whatever its kind, reads the n rows from `win[pend_buf]`, applies them in order, and **writes the post-pending rows back** before any node reads them. A verify step writes exactly that and nothing speculative. So at most 8 rows are ever pending.
- A burst (T over 8) is never lazy. Its accept runs `CM_GDN`, which redoes conv from `gdn_save` and the conv state, before `CM_CONV` moves that state.
- `CM_GDN` with no window is the flush.
- Layer 0 is not double-buffered here: the standalone launcher has no abort. That comes with the tape (B1).

**11. Windows launches.**

- A decode step is one submission group, about 5 to 35 ms. It needs no flush.
- Prefill ends every layer with `hipStreamSynchronize`, and a sparse QSA layer also after every 8 query tiles. A sync is a certain flush; WDDM cannot merge what has already finished. At 512K to 1M one such group is 512 queries: 34 to 69 G MAC, not 0.55 to 1.1 T.
- `max_launch_ms` is the longest host-clock time from the first launch of a group to the return of its sync. Decode already syncs once per step to read its ids, so the timer adds no sync. Every fast subcommand fails above 250.
- A non-blocking flush (`hipEventRecord` then `hipEventQuery`) is not relied on; its behaviour on the Windows HIP SDK is not verified. B27 tries it.

**12. Wave A independence.**

- **PLE Q4_0:** `PLE_KV` decodes rows through `fp_dec_blk`, which has Q4_0, so the kernel side is in Wave A. The engine's host loader has no `PLE_FMT_Q4_0`; that stays the old Task 17, picked by `check-model` (B25), because the reference needs it too.
- **Types:** Task 48a adds IQ3_S, the type most likely to sit beside IQ3_XXS. IQ2_XXS, IQ2_XS, IQ2_S and IQ1_M stay refused at load, by tensor name and type, before any allocation. The owner's `check-model` output for both files is read before Task 62 merges; a type outside the set gets its `fp_dec_blk` case then (B25).
- **DFlash2 does not wait for R9.** M2 cannot test Gate A without a drafter, and the reference's drafter is the only one a replay can check. If R9 says drop before Task 64 starts, stop and ask the owner. Verify, trees, commit and lazy commit serve MTP too.

**13. Bytes and rate per stage (rule K13).** Bytes per token were the only measure. Now every kind declares the bytes its stage reads and writes, and `fpk` prints its rate.

- `fp_bytes_<kind>(const FpCase&)` counts weights at file width, state and KV. Scratch is not counted.
- The rate is measured cold. A stage that runs twice on the same weights reads them from the 96 MiB cache. So the pass cycles the stage's weight pointers through copies that total at least 512 MiB, with `fp_relocate`. The stream baseline reads the same copies.
- Per kind at T = 1 and 8: `gbs` is bytes over stage time; `gbs_net` takes off the time of an empty stage on the same grid; `bw_share` is `gbs_net` over the stream rate. Classes: `ok` at 0.90 or more, `work` from 0.75, `miss` under 0.75 (assumed bars; spec technique 22).
- It is a result, never part of `pass`.
- **Tiling is free, the chain is not (rule K14).** B28 may change rows per task, unrolling and the decode form per shape. It may not change a column order, a sub-block order or a tree. Every such change keeps the bits of `fp_row_chain`.

**14. KV modes.** Modes 1 (INT8) and 2 (INT4) are Wave A, as decision 1 says. Mode 3, `int4h`, is the rotated 4-bit form of spec technique 24. It exists only if B30 is built. The default profile stays 512K with INT8. The arithmetic replay against the reference stays in modes 1 and 2, because a reference snapshot cannot be loaded in mode 3. `fp_kv_pick` never picks mode 3 by itself: it is chosen with `--kv int4h` only.

**15. Side stages.** Wave A's launcher runs stages in program order on one stream. The program's `dep[]` already says which stages are independent. Whether a second stream is worth using is measured first, model-free (Task 73). The two-stream launcher is B29. The tape (B1) needs nothing for this: it runs any stage whose dependencies are done.

## Review Focus

Most likely first. Each has a pinning test in the named task.

1. A binary without the fast path is given `--amd-path fast`. The engine ignores unknown flags, so the reference would run and every fast gate would test the wrong path. Every fast subcommand runs `caps` first and needs the token `fast`; every trace record carries `"path"`; `compare` refuses two traces with the same path unless `--allow-same-path`. Tasks 60, 62, 63.
2. A seam hole: a sampling request, `dump_logits`, a 128-token lookup burst or a direct commit above 8 reaches a reference kernel in fast mode. `matmul_iq` and every reference launch site stop the process and name the site. Task 62 starts by listing every launch site of the forward, draft, commit, head and prefill paths. Tasks 56, 62, 66.
3. The owner's file holds a tensor type the fast decoders do not know. The loader stops before any allocation and names every such tensor and type. Task 50.
4. Pending GDN rows are not applied before something reads the state, or pile up past 8. Task 65 lists the flush points and tests each; Task 52 pins the write-back.
5. A window or tree crosses position 2,051, completes a group inside itself, or has a NaN score or ties at the 512th score. Each token follows its own rule. Tasks 53, 54.
6. A load that does not fit. `fp_plan` counts everything and refuses with the need printed. Tasks 50, 59, 62.

Also pinned: offsets at position 1,048,575 in both KV modes for `QSA_IN`, `QSA_ATT`, `CM_KV` and `CM_IDX` (Tasks 53, 65).

## File Structure

New, under `csrc/amd/fast/` unless a path is given.

| File | Responsibility | Task |
|---|---|---|
| `fp_types.hpp` | kinds, `FpW`, `FpStage`, `FpStep`, `FpDims`, `FpCtx`, scratch list, `fp_grid` | 47, 47a |
| `fp_stubs.hpp` | one stub line per kind not built yet | 47, 47a |
| `fp_launch.hpp` | the standalone launcher; dispatch is generated from the kind list | 47 |
| `fp_case.hpp` | host test harness | 47, 47a |
| `csrc/amd/checks_fp.hpp` | selftest check `fpk`, `FP_KIND_INFO[]` | 47, 47a; one row per stage task |
| `fp_dec.hpp` | integer decode per GGML type; the tile-major layout | 48, 48a |
| `fp_math.hpp`, `fp_q8.hpp`, `fp_prod.hpp` | bit-exact maths; quantise, norm, tree sum; the `c8` and `w16` bodies | 49 |
| `fp_pack.hpp` | load plan, type check, VRAM need | 50 |
| `fp_hc.hpp`, `fp_gdn.hpp`, `fp_qsa.hpp`, `fp_idx.hpp`, `fp_moe.hpp`, `fp_head.hpp`, `fp_ple.hpp` | decode stages | 51 to 57 |
| `fp_program.hpp` | host builder of stage lists | 58, 66, 71 |
| `csrc/amd/dxgi_budget.hpp` | `PagingDxgi`, moved out of `checks_paging.hpp` | 59 |
| `csrc/amd/checks_frames.hpp` | selftest check `frames` (C4) | 61 |
| `fast_path.hpp` | host class `FastPath`, the seam's target | 62, 66, 71 |
| `fp_draft.hpp`, `fp_commit.hpp` | drafter and selectors; commit and lazy commit | 64, 65 |
| `fp_pf_gdn.hpp` | the GDN chunk form | 69 |
| `fp_bw.hpp` | bytes and rate per stage (rule K13) | 72 |
| `csrc/amd/checks_streams.hpp`, `csrc/amd/checks_vmm.hpp` | selftest checks `streams` (C35) and `vmm` (C39) | 73 |

Changed: `csrc/engine_iq.cu` (Tasks 62, 66, 71 only, all inside `#ifdef Q4_AMD_HIP`), `csrc/amd/arith_host.hpp` (48a), `csrc/amd/snap_trace.hpp`, `csrc/amd/defaults_amd.hpp` and `csrc/amd/checks_paging.hpp` (59), `csrc/amd/selftest_amd.cpp` (47, 61), `tools/amd/trace.py` (60), `tools/amd/run.py` and `docs/amd/HOME_RUNS.md` (63), `.github/workflows/amd.yml` (47, 62).

Changed in revision 3's tasks: `csrc/amd/checks_fp.hpp`, `tools/amd/probe_report.py` (72; `amd.yml` only if its probe step names kernels one by one, which the task reports); `csrc/amd/selftest_amd.cpp`, `tests/amd/test_selftest_cli.sh` (73); `tools/amd/offline.py` (74); `tools/amd/run.py` and `tests/test_amd_run_subcommands.py` (72, 73 and 74, one function and one test class each).

**Every stage task (51 to 57, 64, 65, 69) also modifies:** `fp_stubs.hpp` (deletes its own lines), `csrc/amd/checks_fp.hpp` (fills its own rows, the `bytes` hook included once Task 72 has merged) and, if it needs a buffer, its own group in `fp_types.hpp`'s scratch list. Lines and rows are separated by blank lines, so merges do not collide. None edits `fp_launch.hpp`.

## Shared interfaces (Tasks 47 and 47a define them; every later task uses them)

```cpp
namespace q4amd::fp {
constexpr int FP_LDS_WORDS = 7168;                       // 28 KiB per workgroup
constexpr int FP_MAX_T = 128;                            // nodes of a window, tree or burst
constexpr int FP_SEL_Q = 64;                             // queries per QSA tile
constexpr int FP_SEG = 64;                               // tokens per w16 task segment
enum Kind : uint32_t { EMBED, HC_DOWN, HC_UP, HC_CVEC, PLE_KV, PLE_GATE, PLE_CONV, GDN_IN, GDN_CORE,
                       QSA_IN, QSA_SCORE, QSA_PICK, QSA_ATT, QSA_MERGE, BLOCK_OUT, MOE_GATE, MOE_GU, MOE_OUT,
                       HEAD, HEAD_MERGE, DF_EMBED, DF_COEF, DF_QKV, DF_ATT, DF_MERGE, DF_O, DF_GU, DF_DN,
                       DF_HEAD, DF_SELECT, DF_CTX, CM_GDN, CM_CONV, CM_KV, CM_IDX, PF_GDN_PREP, PF_GDN_OUT, KIND_COUNT };
struct FpW { const uint8_t* p; uint32_t type, n, k, row_bytes; };            // one tensor, tile-major (decision 9)
struct FpStage { uint16_t kind, layer; uint32_t n_tasks; uint16_t dep[4]; uint32_t arg[4]; };   // 32 bytes; dep: stage indices, FP_NO_DEP when unused
struct FpStep { int T, pos0; uint8_t sparse, writes_state, head_mode, n_pending, chain, pend_buf;
                int8_t pend_path[8]; int8_t parent[FP_MAX_T]; uint8_t depth[FP_MAX_T]; };
struct FpDims { int max_t, pf_chunk, max_groups; };
struct FpCtx { const FpModel* m; FpScratch* s; FpState* st; FpIo* io; FpStep step; };
Q4AMD_FN uint32_t fp_grid(uint32_t kind, int T, int W, const uint32_t arg[4]);   // n_tasks of a stage: the contract below, in code
Q4AMD_FN int fp_anc(const FpStep&, int i, int d);                                 // slot of node i's ancestor at depth d
// per kind, in its own header:
Q4AMD_FN void fp_ref_<kind>(const FpCtx*, const FpStage*);                                              // host reference, whole stage
template <int W> __device__ void fp_<kind>_wg(const FpCtx*, const FpStage*, uint32_t task, uint32_t* lds);  // one workgroup's task
FP_WRAPPER(<kind>)   // template <int W> __global__ k_amd_fp_<kind>(const FpCtx*, const FpStage*); W = 8: c8 bodies, W = 16: w16
}
```

**Pointers.** A kernel takes two device pointers, to the uploaded `FpCtx` and to its `FpStage` in the uploaded program. Inside the device copies, every pointer of `FpModel`, `FpScratch`, `FpState` and `FpIo` is a device address. The host copies hold host addresses and serve `fp_ref_<kind>`. `FpCtx` carries the step by value, so the host uploads it once per step. A program is uploaded once per shape (T, sparse, tree, head mode) and cached.

**Structs, as built in Task 47** (`task-47-report.md` has every field): `FpModel` holds only `FpW`: `layer[40]` with the `LayerWeightsIQ` names and `exp_gate`, `exp_up`, `exp_down` [256] each; the PLE, head and drafter tensors. `FpState` holds the device pointers of the `AMD_SECS` buffers by GDN index (0 to 29) or QSA index (0 to 9), plus `kv_mode` and `max_seq`. `FpIo` holds `tok_ids`, staged `emb` and `ple_rows`, `out_ids`, `sample_logits`, `topk_v`, `topk_i`, `tree_spec`, `commit_path`, `df_top16_i`, `df_top16_v`, `abort`. A task that adds a pointer adds it to the walker beside it.

**Scratch, after Task 47a.** One X-list, each line with a size class:

| Class | Rows | Buffers |
|---|---|---|
| per-row | `max(max_t, pf_chunk)` | `hyp`, `hyp_ss` [4, 64], `hc_inv`, `down`, `inj`, `mixed` and its Q8, `taps`, `qkvz`, `ba`, `core`, `core_ss` [32, 16], its Q8, `q`, `gate`, `idx_q`, `idx_qs`, `spec_gk`, `sel`, `ex_id`, `ex_w`, `sh_gate`, `sh_act` Q8, `act` Q8 [8, 16 blocks], `ple_k`, `ple_v`, `ple_gv`, `ple_gvn` |
| window | `max_t` | `gdn_save` [30], `ba_save` [30], `idx_save` [10], `head_v`, `head_i` |
| fixed | | `win_kv`, `win_ba` [2][30][8] |
| query tile | 64 | `scores` [64, max_groups], `att_part` [64, 16, 16, 258] |

`slot`, `sh_out`, `normed`, `pend_kv` and `pend_ba` are removed. A Q8 buffer is `FpQ8 { float d; int32_t sum; int8_t q[32]; }` per block of 32.

**The per-kind contract.** `layer` is 0 to 39, or 40 for the output hyper-connection. Product kinds take `task = row_tile + n_row_tiles * seg`. With `W = 8` there is one segment of all T tokens. With `W = 16` a segment is `FP_SEG` tokens. `fp_grid` returns these counts.

| Kind | `n_tasks` | `arg[]` |
|---|---|---|
| `EMBED` | 64 x segs | |
| `HC_DOWN` | 17 x segs (16-row tiles of 260) | `[2]` half: 0 attention, 1 FFN, 2 output |
| `HC_UP` | 64 x segs (32 columns of `mixed`, all four streams) | `[2]` half; `[3]` tap index or `0xFFFFFFFF` |
| `HC_CVEC` | 4 x T | |
| `PLE_KV` | 320 x segs (256 key tiles, 64 value tiles) | |
| `PLE_GATE` | 4 x T | |
| `PLE_CONV` | 32 (256 channels each, all tokens) | |
| `GDN_IN` | 386 x segs | `[2]` 1: write `gdn_save` |
| `GDN_CORE` | 512 (32 heads x 16 stripes of 8 rows, all tokens) | |
| `QSA_IN` | 24 x segs + 1 (16 q heads, 2 k, 2 v, 4 indexer q; the last task builds group keys for all tokens) | |
| `QSA_SCORE` | `occ_grid` key slices | `[0]` first query, `[1]` queries (up to 64) |
| `QSA_PICK` | queries | `[0]`, `[1]` as above |
| `QSA_ATT` | queries x 2 KV heads x 16 splits | `[0]`, `[1]` |
| `QSA_MERGE` | queries x 16 heads | `[0]`, `[1]` |
| `BLOCK_OUT` | 64 x segs | `[2]` 0 GDN, 1 QSA |
| `MOE_GATE` | 32 x segs + ceil(T / 8) router tasks | `[2]` router tasks |
| `MOE_GU` | by slot: T x 8 x 4. By expert: 256 x 4 | `[2]` 0 by slot (T x 8 <= 256), 1 by expert |
| `MOE_OUT` | 64 x segs (32 output rows) | |
| `HEAD` | 512 x ceil(rows / 16) | `[0]` first row, `[1]` rows, `[2]` 0 argmax, 1 logits |
| `HEAD_MERGE` | rows | |

- `MOE_GU` by slot: the task of flat slot `k` owns expert `ex_id[k]` when no earlier slot names it; it then serves every slot that does, with one decode. Others exit. By expert: task `e` scans `ex_id` and builds its token list in LDS. A task is a quarter of the 512 channels: gate and up rows together, SwiGLU, quantise. Both modes give the same bits.
- `MOE_OUT`: per row tile, each distinct expert's down rows are decoded once and dotted with every token that routes to it; cells are then summed in slot order.
- Tasks 64, 65 and 69 add their kinds' rows to this table, in `fp_types.hpp` and in `fp_grid`, as their first step.

**Launcher and harness, as built:** `fp_run_standalone(const FpCtx& c, const FpStage* prog, int n, const FpCtx* d_c, const FpStage* d_prog, hipStream_t)` launches one kernel per stage, in order, grid `n_tasks`, block 256, `W = fp_width(c.step.T)`. `fp_head_mode(enable_sampling, needs_topk, trace)`. `FpCase`, `fp_relocate`, `FpOut`, `fp_max_ulp` in `fp_case.hpp`. `FpKindInfo { name; max_ulp; max_q; fill; out; macs; }` after 47a.

## Shared formats (additions)

- **Trace:** every record gains `"path": "ref"` or `"fast"`. With `--trace-sel`, each record of a sparse step gains `"sel_off"`, the offset of its `[T][10][512]` int32 block in `sel.bin` beside `steps.jsonl`. Both paths write it. With `--trace-draft`, a `draft` record gains `df_top16_i`, `df_top16_v` ([7][16]) and `tree` (8 parents). As built and kept: a tree-verify record has `idx_keys_rows` set to `skipped on tree verify`; a run that never writes its requested snapshot exits 1.
- **Head under `--trace`:** both stages run. The argmax stages write `out_ids`; the logit stages write the top 64. The reference does the same.
- **Flags (AMD build):** `--amd-path ref|fast`; `--amd-follow <dir>` (a step's input ids come from that directory's `steps.jsonl`); `--amd-window <T>` (with `--amd-follow`: tokens run as verify windows of T, each followed by a commit of all T; one `tf` record per token with its top 64); `--amd-tree <spec>` (with `--amd-window`: the window uses that 8-node parent list); `--trace-sel`; `--trace-draft`; `--amd-sel-from <dir>` (QSA selection is read from that trace's `sel.bin`; fast only).
- **Fast-mode refusals:** `--trace-u`, `--trace-router`, `--trace-tree-experts`, `--dump-idx` and `--pf-elide-last` are argument errors with `--amd-path fast` until a Wave B task builds them.
- **Engine lines:** `[fast] vram_need_mib=<n> vram_budget_mib=<n> budget_src=dxgi|hip kv=<mode> kv_reason=<r>` before allocation; `[fast] vram_used_mib=<n> stages_per_step=<n>` after load; `[fast] max_launch_ms=<x>` at exit.
- **`fpk` metrics:** per kind `max_ulp`, `q_flips`, `invariant`, `max_launch_ms`, `tmac_s` where the kind has a `macs` hook (C33), `stage_us` (C1), `gdn_core_ms` at T = 8, 32, 64 (C14's time). From Task 72, per kind at T = 1 and 8 where it has a `bytes` hook: `bytes`, `empty_us`, `stream_gbs`, `gbs`, `gbs_net`, `bw_share`, `bw_class` (C34).
- **Selftest checks added:** `streams` (C35) and `vmm` (C39), both in `day-one`.
- **Offline verbs added:** `kvrot` (C36), `trim` (C37), `rowset` (C38).
- **Reserved for Wave B, not parsed in Wave A:** `--kv int4h` (B30), `--df-cost <file>` (B31), `--df-ctx-rows <n>` (B32), `--kv-paged` (B33), `--amd-streams 1|2` (B29).

---

## Wave A

Every C++ task ends the same way; the checkboxes say what differs. "CI green" means `host-cpp`, `hip-selftest` (zero scratch, 0 errors), `hip-linux` and `python` on the task branch, and `python -m unittest tests.test_nvidia_isolation` OK locally.

### Task 47: Types, kind table, standalone launcher, check `fpk` (CI). Built.

On `amd/p2-t47`. It produced `fp_types.hpp`, `fp_stubs.hpp`, `fp_launch.hpp`, `fp_case.hpp`, `csrc/amd/checks_fp.hpp`, `tests/amd/test_fp_types.cpp`, the `fpk` and `frames` rows of `selftest_amd.cpp`, and the `k_amd_fp_` grep in `amd.yml`. Three interfaces differ from revision 1 and are kept: `fp_<kind>_wg` is `template <int W>`; `fp_run_standalone` takes the device copies; `FpKindInfo::fill(FpCase&, seed)` returns the `FpStage`. The scratch buffer `hyper` is `hyp` (a Windows macro). `task-47-report.md` is the reference.

### Task 47a (fix): types for revision 2 (CI)

Task 47 is built. This is a fix on that code, on a branch cut from `amd/p2-t48`. It runs first, beside 48a.

**Files:** Modify `csrc/amd/fast/fp_types.hpp`, `fp_stubs.hpp`, `fp_launch.hpp` (the kind list only), `fp_case.hpp`, `csrc/amd/checks_fp.hpp`, `tests/amd/test_fp_types.cpp`.

**Interfaces:** Everything in "Shared interfaces" that Task 47 did not build:

- The 37 kinds, their names, one `FP_STUB` line and one `FP_KIND_INFO` row each.
- `FpStage` with `dep[4]` and `FP_NO_DEP = 0xFFFF`; still 32 bytes.
- `FpStep` with `chain`, `pend_buf`, `pend_path[8]`, `depth[]`; `void fp_step_fill(FpStep&)` computes `depth` from `parent` and fails on `parent[i] >= i`; `fp_anc`.
- `FpDims`; `fp_buf_bytes(b, dims)`, `fp_buf_off(b, dims)`, `fp_scratch_bytes(dims)`, `fp_scratch_bind(s, base, dims)`. The X-list gains a class column and the buffers of the table above. `FP_SCRATCH_BYTES` goes.
- `fp_grid`, per the contract table; an unknown kind returns 0.
- `FpKindInfo` gains `uint32_t max_q` and `uint64_t (*macs)(const FpCase&)`. Every `max_ulp` and `max_q` is 0. `fpk` compares `FP_I8` outputs within `max_q` and reports `q_flips`; its T list gains 130 (three segments) for kinds whose `fill` supports a chain, with slots 0, 63, 64 and 129 in the invariance pass.

- [ ] **Step 1: Write the failing tests**

```cpp
void test_scratch_scales_with_dims();          // {128, 2048}, {64, 512}, {8, 0}: every buffer disjoint, size_t offsets, per-row buffers hold max(max_t, pf_chunk)
void test_no_slot_buffer();                    // the names slot, sh_out, normed, pend_kv are gone
void test_stage_is_32_bytes_with_four_deps();
void test_step_fill_depth_and_anc();           // a chain, a comb, a 3-leaf tree; parent[i] >= i is refused
void test_chain_step_ignores_parents();        // chain = 1, T = 2048: fp_anc(i, d) == d
void test_grid_matches_contract();             // every row of the contract table at T = 1, 8, 16, 130, 2048
void test_kind_table_has_every_kind_once();    // 37 rows
void test_q_bound_is_separate();               // an I8 output off by 1 fails at max_q 0, passes at 1, and counts q_flips
```

- [ ] **Step 2: Commit and push** `git commit -m "Add failing type tests for revision 2"`. Verify (CI): `host-cpp` red.
- [ ] **Step 3: Implement.** Built tests that name a removed buffer or the old `dep` are updated, not deleted.
- [ ] **Step 4: Commit and push** `git commit -m "Size scratch at load, split the kinds and widen stage deps"`. Verify (CI): all jobs green; the spill report lists 74 `k_amd_fp_*` kernels with zero scratch.

### Task 48: Integer decode per type (CI). Built.

On `amd/p2-t48`. It produced `fp_dec.hpp` and `tests/amd/test_fp_dec.cpp`: `FpSub`, `fp_dec_sub`, `fp_dec_blk(type, blk, j, out)`, `fp_blk_bytes`, `fp_blk_subs`, `fp_sub_len`, `fp_type_known`, `fp_type_float`, for Q8_0, Q6_K, Q5_K, Q4_K, IQ4_XS, IQ4_NL, Q4_0 and IQ3_XXS. A weight is `q[i] * dw - mw`; `mw` is positive. Q8_0 decodes over [-128, 127]. `fp_dec_blk` is forced inline on the device. `task-48-report.md` is the reference.

### Task 48a (fix): the table clash, the layout and IQ3_S (CI)

Task 48 is built. This is a fix on that code, on a branch cut from `amd/p2-t48`. It runs first, beside 47a. Task 49 starts from both.

**Files:** Modify `csrc/amd/arith_host.hpp`, `csrc/amd/fast/fp_dec.hpp`, `tests/amd/test_fp_dec.cpp`. Create `tests/amd/test_fp_tables_tu.cpp`.

**Interfaces:**

- **The `NGRID_IQ1S` clash.** `arith_host.hpp` defines the global `constexpr int NGRID_IQ1S` under `Q4AMD_WITH_IQ3_TABLES`, and `csrc/ggml_iq_tables.cuh:10` defines the same name. Fix: `arith_host.hpp` wraps its line in `#ifndef Q4AMD_HAVE_NGRID_IQ1S`. A translation unit that already has the engine's tables defines that macro before any fast header; Task 62 does so in `engine_iq.cu`, inside `#ifdef Q4_AMD_HIP`. `ggml_iq_tables.cuh` is not edited.
- **The layout (decision 9).** `Q4AMD_FN const uint8_t* fp_blk_at(const FpW&, uint32_t row, uint32_t b)`, `Q4AMD_FN size_t fp_w_bytes(uint32_t type, uint32_t n, uint32_t k)`, and host-only `void fp_repack(uint32_t type, uint32_t n, uint32_t k, const uint8_t* src_rows, uint8_t* dst)`.
- **IQ3_S** joins the integer types: block of 110 B, sub-blocks of 32, `dw = d * (float)(1 + 2 * s)`, codes from `q4iq::h_iq3s_grid` with their sign bits.

- [ ] **Step 1: Write the failing tests**

```cpp
// test_fp_tables_tu.cpp: defines NGRID_IQ1S and Q4AMD_HAVE_NGRID_IQ1S as the engine will, then includes fp_dec.hpp; it must compile and link
void test_layout_round_trips();          // every type, n in {16, 64, 260, 2048}: fp_dec_blk at fp_blk_at(row, b) on the repacked tensor equals fp_dec_sub on the raw row
void test_layout_adds_no_bytes();        // fp_w_bytes == n * raw row bytes, n = 260 included
void test_tile_blocks_are_contiguous();  // the 16 blocks of one tile and one block column are one byte range
void test_iq3s_matches_dequant_block();  // 4,096 random blocks, bit for bit; |q| <= 15
```

- [ ] **Step 2: Commit and push** `git commit -m "Add failing layout, IQ3_S and table-clash tests"`. Verify (CI): `host-cpp` red.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Commit and push** `git commit -m "Define the tile-major layout, add IQ3_S and guard NGRID_IQ1S"`. Verify (CI): all jobs green.

### Task 49: Bit-exact maths, quantise, norm and the two product bodies (CI)

**Files:** Create `csrc/amd/fast/fp_math.hpp`, `fp_q8.hpp`, `fp_prod.hpp`, `tests/amd/test_fp_prod.cpp`.

**Interfaces:** Consumes Tasks 47a and 48a. Produces:

- `fp_math.hpp`: `Q4AMD_FN float fp_exp_neg(float)`, `fp_sigmoid`, `fp_silu`, `Q4AMD_FN void fp_sincos(double ang, float* sn, float* cs)`, `fp_rint`, `fp_inv_sqrt(float)` (`1.0f / sqrtf`), BF16 and FP16 conversions as bit operations.
- `fp_q8.hpp`: `Q4AMD_FN float fp_tree_sum(const float* v, int n)` and `fp_tree_finish(const float* partials, int n_partials)` (decision 4: finishing the per-tile partials equals the whole tree); `Q4AMD_FN void fp_q8_quant(const float* x32, FpQ8* out)` (the reference's scale rule from `k_hc_mix_finalize_q8`).
- `fp_prod.hpp`: `Q4AMD_FN float fp_row_chain(const FpW&, uint32_t row, const FpQ8* x)`, the host form of decision 3. `Q4AMD_FN float fp_row_float(const FpW&, uint32_t row, const uint16_t* x_bf16)` for F32 and BF16 tensors (the router): one `fmaf` per column in ascending order, the same body at every T.
- `template <int C> __device__ void fp_rows_c8(const FpW&, int row0, int rows, const FpQ8* x, int x_stride, float* y, uint32_t* lds)`: C in {1, 2, 4, 8}; `y` is [rows][C].
- `__device__ void fp_rows_w16(const FpW&, int row0, int rows, const int* tok, int n_tok, const FpQ8* x, int x_stride, float* y, uint32_t* lds)`: tiles of 16 tokens from the list, K-slices of 256 columns in LDS.
- Host models `fp_model_c8` and `fp_model_w16`, which follow the device tiling with `dp4a_ss` and the built WMMA emulation.

Start from built, zero-scratch code: `k_amd_fc_sudot4` (`checks_dot2.hpp`) for `c8`; `k_amd_cgemm_i8` and `cgemm_decode.hpp` for `w16`.

- [ ] **Step 1: Write the failing tests**

```cpp
void test_chain_equals_iq3_row_int8();        // IQ3_XXS rows: fp_row_chain == iq3_row_int8, bit for bit
void test_c8_equals_chain_every_slot();       // C = 1, 2, 4, 8; T = 1..8; every slot; every type: bits equal fp_row_chain
void test_w16_equals_chain();                 // T = 9, 15, 16, 17, 64, 128, shuffled token lists: bits equal fp_row_chain
void test_c8_and_w16_agree();                 // the same token through both bodies: equal bits (rule K9)
void test_partial_tile_does_not_leak();       // T = 9, 15, 17: tokens past T never reach y
void test_q8_minus_128_weights();             // Q8_0 rows of 0x80: both bodies equal the chain
void test_tree_sum_is_fixed();                // n = 128, 256, 2048, 8192 and n = 100 (padded): the written-out tree; differs from a left fold on a chosen input
void test_tree_finish_equals_whole();         // 64 partials of 32 values finish to fp_tree_sum of the 2,048
void test_quant_matches_reference_rule();     // edge blocks: all zero, one huge value, NaN
void test_float_row_is_one_ascending_chain(); // F32 and BF16 rows, equal in every slot
void test_exp_and_sincos_are_close_and_fixed(); // within 2 ulp of libm over a sweep; pinned bit patterns for 32 inputs, positions to 1,048,575
```

- [ ] **Step 2: Push; `host-cpp` fails.**
- [ ] **Step 3: Implement.** `fmaf` is written out; nothing relies on contraction.
- [ ] **Step 4: CI green.** A probe kernel per body with the runtime type switch is in the spill report with zero scratch; its VGPR count goes in the task report. If scratch shows, or the count passes 96: the wrapper takes the type as a third template argument for the types `check-model` lists. Report that before coding it.
- [ ] **Step 5: Commit** `git commit -m "Add fast-path maths, quantise, norm and product bodies"`.

### Task 50: Load plan, type check and the VRAM need (CI)

**Files:** Create `csrc/amd/fast/fp_pack.hpp`, `tests/amd/test_fp_pack.cpp`.

**Interfaces:** Consumes Tasks 47a, 48a and `gguf_trunk.hpp`. Produces `struct FpPlan { std::vector<FpTensorPlan> t; FpDims dims; uint64_t weight_bytes, kv_bytes, state_bytes, scratch_bytes, io_bytes, need_bytes; std::vector<std::string> unknown; }` and `bool fp_plan(const gguf_trunk::TrunkReader&, int max_seq, int kv_mode, FpDims, bool has_dflash, bool sampling, FpPlan&, std::string& err)`. It runs before any allocation. `kv_bytes` and `state_bytes` mirror the engine's own allocations (`allocate_states_and_scratch` and the KV loop) for the sections of `AMD_SECS`. `need_bytes` adds `FP_RUNTIME_MIB`. On an unknown type it fills `unknown` with every `<tensor>: <type>` and fails.

- [ ] **Step 1: Write the failing tests**

```cpp
void test_unknown_types_are_all_named();      // a trunk with IQ2_XS and IQ1_M tensors: false; err names both tensors and both types; F32, BF16 and IQ3_S are planned
void test_missing_tensor_is_named();
void test_kv_bytes_per_mode();                // 524,288 INT8: 10,880 B per token + 330; 1,048,576 INT4: 5,760 + 330
void test_need_counts_every_part();           // need == the sum of the parts + runtime; scratch follows FpDims; no BLAS scratch
void test_need_grows_with_pf_chunk();         // 2,048 against 8,192
void test_mtp_layer_is_tolerated();           // a trunk with blk.40: planned as skipped, not an error
void test_plan_bytes_equal_repacked_bytes();  // weight_bytes == the sum of fp_w_bytes
```

- [ ] **Step 2: Push; `host-cpp` fails.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: CI green.**
- [ ] **Step 5: Commit** `git commit -m "Add fast-path load plan and VRAM need"`.

### Tasks 51 to 57: decode stages (CI; parallel, one header each)

Each task creates its header and `tests/amd/test_<header>.cpp`. It also modifies `fp_stubs.hpp`, `csrc/amd/checks_fp.hpp` and, if needed, its scratch group (see "File Structure"). Each consumes Tasks 47a and 49. Shared steps:

- [ ] **Step 1: Write the failing tests** listed in the task's row, plus `test_ref_is_batch_invariant` (token 0 in every slot of T = 2, 4, 8, 9, 16, 64, and in slots 0, 63, 64 and 129 of a 130-token chain, equals T=1, bit for bit), `test_tree_node_equals_its_chain` where the row says "tree", and `test_grid_is_fp_grid` (the header decodes `task` as the contract says).
- [ ] **Step 2: Push; `host-cpp` fails.**
- [ ] **Step 3: Implement** `fp_ref_<kind>`, `fp_<kind>_wg`, `fp_fill_<kind>`, `fp_out_<kind>`, `fp_bytes_<kind>` (decision 13; with a test that it equals the bytes the host reference touches in weights, state and KV) and the wrappers, mirroring the named reference kernels (decision 2). Shapes and the type are template constants of each body where the kind has one shape (rule K14).
- [ ] **Step 4: CI green**, zero scratch for every new wrapper; the VGPR count of the `W = 8` wrappers goes in the task report.
- [ ] **Step 5: Commit** `git commit -m "Add fast-path <name> stages"`.

| Task | Header | Kinds | Tests beyond the shared ones |
|---|---|---|---|
| 51 | `fp_hc.hpp` | `EMBED`, `HC_DOWN`, `HC_UP`, `HC_CVEC`, `BLOCK_OUT` | `test_embed_reads_staged_rows`; `test_tap_layers` (taps at layers 20, 24, 28, 32, 36 only); `test_every_hyp_writer_writes_partials`; `test_down_finishes_norm_from_partials` (equals a whole-vector norm); `test_cvec_stage_equals_reference_projection`; `test_block_out_prologue_gdn_and_qsa` |
| 52 | `fp_gdn.hpp` | `GDN_IN`, `GDN_CORE` | tree; `test_conv_in_prologue_equals_one_pass`; `test_pending_rows_equal_eager_commit` (n_pending 0 to 8: the state equals an eager commit's, bit for bit); `test_verify_writes_only_post_pending_rows`; `test_no_pending_no_write_on_verify`; `test_window_rows_go_to_the_other_buffer`; `test_writing_step_writes_each_row_once`; `test_save_rows_per_layer` |
| 53 | `fp_qsa.hpp` | `QSA_IN`, `QSA_ATT`, `QSA_MERGE` | tree; `test_kv_rows_int8_and_int4_match_reference_layout` (512 and 256 B per token, 32 B of scales each); `test_offsets_at_position_1048575` (both modes, `size_t`); `test_siblings_use_their_own_slots`; `test_logical_position_drives_rope_and_mask`; `test_split_bounds_depend_on_n_items_only` (T = 1, 8, 128, dense and sparse); `test_dense_and_sparse_lists_agree_at_2051`; `test_spec_group_key_equals_committed_key`; `test_verify_never_writes_group_keys`; `test_window_sees_earlier_window_rows` |
| 54 | `fp_idx.hpp` | `QSA_SCORE`, `QSA_PICK` | `test_selection_equals_topk512_exact` (65,536 and 131,072 groups, 8 queries); `test_ties_nan_and_zero_scores`; `test_fewer_than_512_groups_lists_all`; `test_window_crossing_2051` (per token); `test_in_window_group_competes` (a group ended at node 3 is a candidate for nodes 3 to 7 on its path, and for no sibling branch); `test_nospec_and_window_give_equal_sel`; `test_pick_lds_is_a_histogram` (LDS use at most 4 KiB); `test_two_query_tiles_equal_one`; `test_sel_from_overrides` |
| 55 | `fp_moe.hpp` | `MOE_GATE`, `MOE_GU`, `MOE_OUT` | `test_router_top8_ties_to_lower_id`; `test_slot_sum_order_is_fixed` (rule K10: a shuffled expert order gives equal bits); `test_by_slot_equals_by_expert`; `test_expert_shared_by_tokens_decodes_once` (host model counts decodes, both stages); `test_mixed_expert_types`; `test_act_is_q8_and_lds_under_24_kib`; `test_out_writes_hyp_and_partials` |
| 56 | `fp_head.hpp` | `HEAD`, `HEAD_MERGE` | `test_argmax_ties_to_lower_id`; `test_no_logit_row_on_argmax_mode` (rule K12); `test_logit_mode_16_rows_at_a_time` (T = 1, 16, 17, 64); `test_argmax_equals_argmax_of_logits` (the two modes agree, lower id on ties); `test_head_mode` |
| 57 | `fp_ple.hpp` | `PLE_KV`, `PLE_GATE`, `PLE_CONV` | tree; `test_row_formats_iq4nl_q8_bf16_q4_0`; `test_gate_norms_finish_from_partials`; `test_prev_commit_only_on_writing_step` |

Notes that decide something:

- **52.** `GDN_CORE` keeps the recurrence grid. Stripe 0 of each head writes that head's window rows. Decision 10 is its contract. The step, the fold of pending rows and (in Task 65) `CM_GDN` call one inline function, `Q4AMD_FN void fp_gdn_col(float* row, const float* k, float v, float beta, float decay)`, for a column's decay, dot and update (rule K5, revision 5). Add `test_fold_step_and_commit_share_fp_gdn_col`: the three paths give equal bits on 4,096 random columns. If the built reference splits the column differently, keep its operation order and report the signature used.
- **54.** `QSA_SCORE` makes one pass over the committed keys for the tile's queries, then scores `spec_gk`. `QSA_PICK` is a radix select over the query's score row: histogram passes on the float bits, then one pass in index order.
- **56.** In logit mode the stage writes `d_sample_logits` and the engine then runs its own `k_logits_topk64_stage1` and `stage2`, unchanged, so sampling and rejection sampling keep their exact code. This is the GEN_S fix: a temperature-0 `GEN_S` request no longer pays for logits and a top 64.

### Task 58: Decode program builder (CI; parallel, after 47a)

**Files:** Create `csrc/amd/fast/fp_program.hpp`, `tests/amd/test_fp_program.cpp`.

**Interfaces:** Produces `int fp_build_forward(const FpStep&, const FpDims&, bool run_head, bool cvec, FpStage* out, int cap)` for nospec steps and verify windows. `n_tasks` comes from `fp_grid`. A stage's `dep[]` names the last writers of what it reads, and every stage still reading a buffer it overwrites; stages already ordered through another dep are left out. A stage that would need more than four fails the build.

- [ ] **Step 1: Write the failing tests**

```cpp
void test_layer_pattern();                    // QSA kinds where l % 4 == 3; PLE at layer 1; taps at 20..36
void test_stage_counts();                     // dense 418, sparse 438, T = 128: 438 and 478, cvec +40, no head -4
void test_narrow_stages_are_the_listed_ones(); // at T = 1 only QSA_PICK, HEAD_MERGE, PLE_GATE have fewer than 16 tasks
void test_deps_cover_scratch_reuse();         // replay the program on a model of scratch in any dep-respecting order: every read sees its writer
void test_no_stage_needs_five_deps();
void test_sparse_flag_is_any_token_past_2050(); // pos0 + max depth >= 2051, as the engine's cur_pos + T > 2051 for a chain
void test_query_tiles();                      // T = 65: two tiles; T = 64: one
```

- [ ] **Step 2: Push; `host-cpp` fails.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: CI green.**
- [ ] **Step 5: Commit** `git commit -m "Add fast-path decode program builder"`.

### Task 59: Snapshot gating, the KV choice and the DXGI budget (CI; parallel)

**Files:** Create `csrc/amd/dxgi_budget.hpp`. Modify `csrc/amd/checks_paging.hpp` (includes it; no behaviour change), `csrc/amd/snap_trace.hpp`, `csrc/amd/defaults_amd.hpp`, `tests/amd/test_snap_trace.cpp`, `tests/amd/test_defaults_amd.cpp`.

**Interfaces:**

- `inline bool snap_due(bool armed, bool done, int cur_pos, int snap_at, bool has_dflash, bool snap_df, bool df_window, int df_ctx_len)`: the expression of `amd_after_step` as a function, unchanged in meaning. Task 62 makes the engine call it.
- `struct KvPick { int mode; const char* reason; }` and `inline KvPick fp_kv_pick(int req_mode, int max_seq, uint64_t need_int8, uint64_t need_int4, uint64_t budget)`: decision 8. `mode` is 0 for a refusal.
- `inline uint64_t fp_budget_bytes(uint64_t hip_free, bool has_dxgi, uint64_t dxgi_budget, uint64_t dxgi_usage)`: decision 8, less `VRAM_RESERVE_MIB`, never below 0.
- `constexpr int REF_BLAS_SCRATCH_MIB = 288`, added to each `BANDS` need for the reference.
- `kv_mode_default` is not changed.

- [ ] **Step 1: Write the failing tests**

```cpp
void test_snap_due_waits_for_position();
void test_snap_due_waits_for_complete_drafter_window();   // df_ctx_len != cur_pos -> false; nospec (snap_df false) -> true
void test_snap_due_fires_once();
void test_kv_pick_default_is_int8_to_512k();              // fits: {1, "default"} at 65,536 and 524,288; 524,289 -> {2, "default"}
void test_kv_pick_falls_to_int4_when_int8_does_not_fit(); // {2, "fit"}
void test_kv_pick_refuses_when_nothing_fits();            // mode 0
void test_kv_pick_never_overrides_a_flag();               // --kv int8 that does not fit: mode 0, not INT4
void test_budget_takes_the_smaller_and_the_reserve();     // DXGI under HIP free; DXGI absent; usage over budget -> 0
void test_band_need_counts_blas_scratch();
```

- [ ] **Step 2: Push; `host-cpp` fails.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: CI green.** `paging` still lists and runs as before.
- [ ] **Step 5: Commit** `git commit -m "Add snap_due, the KV choice and the DXGI budget helper"`.

### Task 60: Trace tools for the fast path (local; parallel)

**Files:** Modify `tools/amd/trace.py`, `tests/test_amd_trace.py`.

**Interfaces:** CLI subcommands of the same names.

- `compare` gains a `paths` check: two traces with the same `path` fail a non-exact compare unless `--allow-same-path`.
- `layers(ref_file, cand_file, B)`: per layer 0..40 `max_abs`, `rel_rms`, and `first_over`, the first layer whose `rel_rms` passes 1e-2.
- `snapdiff(a, b, max_rel=None, max_q=None)`: per section `max_rel`, `max_q` (largest int8 or int4 code difference), `diff_share`, `equal`. With thresholds it fails on a float section over `max_rel` or an integer section over `max_q`, and names the section. Without, it only reports.
- `invariance(dirs)`: per position, the `tf` rows of every directory must be equal as text.
- `sel_overlap(ref, cand)`: median and minimum overlap per QSA layer, from `sel.bin`.
- `argmax(dir)`: in every record the output id is the id of the largest top-64 logit, the lower id on ties.
- `draft(ref, cand)`: per drafted position, the top id is equal where the reference's margin is over 0.1; worst value difference over shared ids; share of equal `tree` lists.
- The bounds 1e-2 (`layers`) and the `snapdiff` and `draft` thresholds the runs pass are proposals, tightened after the first on-card run, as the parent does for its own.

- [ ] **Step 1: Write the failing tests** `test_layers_names_first_bad_layer`, `test_layers_rejects_size_mismatch`, `test_snapdiff_reports_each_section`, `test_snapdiff_threshold_names_the_section`, `test_snapdiff_int_sections_use_max_q`, `test_invariance_names_position_and_window`, `test_invariance_needs_equal_positions`, `test_sel_overlap_reads_sel_bin_and_ignores_dense`, `test_compare_refuses_same_path`, `test_compare_allow_same_path`, `test_compare_accepts_old_trace_without_path_only_with_exact`, `test_argmax_catches_a_wrong_id_and_a_tie`, `test_draft_margin_rule`.
- [ ] **Step 2: Run** `python -m unittest tests.test_amd_trace -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the same. Expected: OK.
- [ ] **Step 5: Commit** `git commit -m "Add layer, snapshot, invariance, selection, argmax and draft compares"`.

### Task 61: Check `frames`, frame pacing against kernel length (CI, then home; after 47a)

**Files:** Create `csrc/amd/checks_frames.hpp`; replace the `frames` stub line in `selftest_amd.cpp` with its include.

**Interfaces:** `static Res frames(Ctx& x)`. Collector C4. Kernels of 8, 16, 33, 50, 100 and 150 ms, back to back for 60 s each (10 s with `--quick`), with `hipStreamSynchronize` between launches. Dropped and late frames come from `DwmGetCompositionTimingInfo` before and after each length. Metrics: `dropped[6]`, `late[6]`, `safe_ms` (the longest length with zero added dropped frames), `max_launch_ms`. A second pass repeats the 16 ms length with the event flush of decision 11 in place of the sync and reports `event_flush_ms`, the host time of 100 launches; it does not affect `pass`. Off Windows the frame fields are null. Run with a video playing; on a static desktop it passes by itself.

- [ ] **Step 1: Add** `frames` to the CLI test: listed, prints one JSON line, refuses without a device.
- [ ] **Step 2: Push; `hip-selftest` fails** (stub).
- [ ] **Step 3: Implement** `k_amd_frames_spin` (a bounded `wall_clock64` loop) and the check.
- [ ] **Step 4: CI green.**
- [ ] **Step 5: Commit** `git commit -m "Add the frames check"`.

### Task 62: Seam, part 1: load, forward, head (CI)

**Files:** Create `csrc/amd/fast/fast_path.hpp`. Modify `csrc/engine_iq.cu` (inside `#ifdef Q4_AMD_HIP`), `tests/amd/test_engine_flags.sh`, `.github/workflows/amd.yml` (one line: `grep -F k_amd_fp_ spills.md`).

**Interfaces:** Consumes Tasks 47a to 59. Produces:

```cpp
struct FastPath {
  bool load(const gguf_trunk::TrunkReader&, const FpPlan&, const FpState&, const FpIo&, std::string& err);
  void forward(FpStep, bool run_head, hipStream_t);           // fills depth, builds or reuses the program, uploads the step, runs it
  void head(int rows, int head_mode, hipStream_t);            // logit mode: 16 rows per launch, then the engine's top-64 stages
  void flush(hipStream_t);                                    // no pending rows yet: a no-op until Task 65
  double max_launch_ms() const;                               // decision 11
};
```

Engine edits, all guarded:

- `#define Q4AMD_HAVE_NGRID_IQ1S` before the fast includes (Task 48a).
- `--amd-path`, `--amd-follow`, `--amd-window`, `--amd-tree`, `--trace-sel`, `--amd-sel-from`; `--caps` adds `fast`; the fast-mode refusals of "Shared formats".
- `init`, with `fast`: `fp_plan` for INT8 and for INT4; `fp_budget_bytes` from `hipMemGetInfo` and `PagingDxgi`; `fp_kv_pick`; print the `[fast]` plan line; refuse with both needs printed when the pick is 0. Then skip the reference repack and scratch, allocate, `load`, and print `vram_used_mib`.
- `forward_target_body` and `launch_output_hc_and_lmhead`: dispatch to `forward` and `head`. `matmul_iq`: with `fast`, `die("reference kernel on the fast path: " + W.name)`. A step with `pos0 + T > max_seq` dies with both numbers.
- `amd_after_step` calls `snap_due`. `amd_record` writes `path`, and `sel_off` under `--trace-sel` (both paths). `amd_hyper_copy` reads the fast `hyp` in fast mode, so `--trace-layers-step` works on both paths. Under `--trace` the head runs argmax, then logits.
- Seam sites not built yet (`dflash2_draft_body`, `dflash2_commit_ctx`, `commit_verify_state_body`, `dump_logits`, `profile_step_latency`, prefill above 8 tokens) stop with `not built on the fast path: <site>`. Prefill in fast mode runs as nospec steps until Task 71.

- [ ] **Step 0: List the launch sites.** Every `<<<` and `matmul_iq` reachable from the forward, head, draft, commit and prefill bodies goes in the task report with the kind that replaces it, or the stop that guards it. A site with neither is a finding to report before coding.
- [ ] **Step 1: Write the failing cases** in `test_engine_flags.sh`: `--caps` has `fast`; `--amd-path bogus` exits 2; `--amd-path fast --kv bf16` exits 2; each refused flag with `fast` exits 2 and names itself; `--amd-window` without `--amd-follow` exits 2; `--amd-sel-from` with `--amd-path ref` exits 2.
- [ ] **Step 2: Push; `hip-linux` fails** on the new cases.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: CI green.** The engine's spill report lists the `k_amd_fp_*` wrappers with zero scratch.
- [ ] **Step 5: Commit** `git commit -m "Add the fast-path seam for load, forward and head"`.

### Task 63: Home runs for the fast path (local, then home; after 60)

**Files:** Modify `tools/amd/run.py`, `docs/amd/HOME_RUNS.md`, `tests/test_amd_run_subcommands.py`.

**Interfaces:** Consumes `_caps`, `_engine`, `_selftest`, `_checks`, `Run`, `trace` (Task 60). New subcommands in `SUBCOMMANDS`; each starts with `caps` and needs the token `fast`. Every one fails on `max_launch_ms` over 250 and runs `trace argmax` on every fast trace. `gate-a` and `gate-b` gain `--path fast`, which adds `--amd-path fast` and the same `caps` step.

| Subcommand | Steps | Pass rule |
|---|---|---|
| `fast-kernels` | `selftest --check r0,fpk,frames` | every built kind: `max_ulp` 0, `q_flips` 0, `invariant` true, `max_launch_ms` under 250. Reports `tmac_s`, `stage_us`, `gdn_core_ms`, `safe_ms` |
| `fast-smoke` | reference, 3 prompts (short, 2K, 8K): `--mode nospec --max-new 4 --trace --trace-sel --trace-layers-step 0`, once with `--snap-save` at the prompt's end and once at 4 tokens later; fast: `--snap-load`, `--amd-follow <ref>`, `--amd-sel-from <ref>`, same flags, `--snap-save` after the 4 steps; `compare`, `layers`, `snapdiff` with thresholds on the later snapshots | `compare` passes on all 4 steps; `first_over` is null; `snapdiff` passes; `vram_used_mib` within 256 of the plan. Reports ms per token against 5.62 |
| `fast-invariance` | fast, from one snapshot, 64 tokens followed at `--amd-window` 1, 2, 4, 8, 16 and at 3 tree specs, from a start below and a start across position 2,051; `invariance` | every position equal across all runs; the two T=1 runs equal (determinism) |
| `fast-replay` | reference traces (`--trace-sel --trace-draft`) and snapshots over the Gate A board and one snapshot each at 128K and 246K (`--quick`: 200 steps, no long snapshots); fast follows each with `--amd-sel-from`; `compare`, `snapdiff`, `draft`. Then, from the long snapshots, fast again with its own selection; `sel_overlap` | at least 2,000 steps; `compare`, `snapdiff` and `draft` pass on each. `sel_overlap`, and `compare` on the own-selection run, are reported |
| `fast-prefill` | fast: a 2K and a 20K prompt prefilled by chunks, and the same tokens followed at window 1 (`--quick`: 2K only; the 20K leg is about 20,000 single steps, a few minutes); `compare --allow-same-path` on the first generated token; `snapdiff` with thresholds. Then the reference's prefill of the 2K prompt; `snapdiff` and `compare` against it | the fast-against-fast `compare` and `snapdiff` pass. Reports tok/s against 12,069, `nongemm_ms` per 2K chunk against 25.5, and per section the drift against the reference |

- [ ] **Step 1: Write the failing tests** (doubles as in the file)

```python
class Fast(EngineBase):
    def test_fast_runs_fail_at_caps_on_old_engine(self):      # AMD_CAPS lacks "fast" -> failed_step "caps", no engine step
    def test_fast_smoke_passes_follow_snapshot_and_sel_from(self):
    def test_fast_smoke_fails_on_first_over(self):            # first_over 17 -> failed_step "layers", results name layer 17
    def test_fast_smoke_fails_on_snapdiff_section(self):      # gdn_state over the bound -> failed_step "snapdiff"
    def test_fast_smoke_fails_on_vram_over_plan(self):
    def test_fast_smoke_fails_on_same_path(self):
    def test_fast_runs_fail_on_argmax_mismatch(self):
    def test_fast_invariance_runs_five_windows_trees_and_both_starts(self):
    def test_fast_replay_needs_2000_steps(self):              # 1,500 steps -> failed
    def test_fast_replay_quick_skips_long_snapshots(self):
    def test_fast_replay_reports_overlap_without_judging_it(self):
    def test_fast_replay_fails_on_draft(self):
    def test_fast_kernels_stub_kind_is_reported_not_failed(self):
    def test_fast_kernels_fails_over_250ms(self):
    def test_fast_prefill_allows_same_path(self):
    def test_fast_prefill_reports_nongemm_budget_and_ref_drift(self):   # nongemm_ms 30 -> status ok, meets_25p5 false
    def test_gate_a_path_fast_adds_flag_and_caps(self):
    def test_gate_b_path_fast_adds_flag_and_caps(self):
```

- [ ] **Step 2: Run** `python -m unittest tests.test_amd_run_subcommands -v`. Expected: FAIL, unknown subcommands.
- [ ] **Step 3: Implement**, and add `HOME_RUNS.md` steps 12 to 16 (one line each, in the order of the table, then `gate-a --path fast`).
- [ ] **Step 4: Run** `python -m unittest discover -s tests -v`. Expected: OK but the 19 known errors.
- [ ] **Step 5: Commit** `git commit -m "Add fast-path home runs"`.
- [ ] **Step 6 (home, M1):** read `check-model` for both files (decision 12); then `fast-kernels`, then `fast-smoke`.

### Task 64: Drafter and selectors (CI; parallel with 65)

**Files:** Create `csrc/amd/fast/fp_draft.hpp`, `tests/amd/test_fp_draft.cpp`. Modifies the three shared files.

**Interfaces:** Mirrors `dflash2_draft_body` and `dflash2_commit_ctx`. Kinds, one stage each per drafter layer unless said: `DF_EMBED` (once), `DF_COEF` (the conv coefficient product; twice per layer, `arg[2]` says which), `DF_QKV` (conv and quantise in its prologue, the product, per-head norm and RoPE), `DF_ATT`, `DF_MERGE`, `DF_O` (product, conv, add, norm partials), `DF_GU` (product and SwiGLU), `DF_DN` (product, conv, add, norm partials), `DF_HEAD` (once: the 98,304-id head parts and the selector projection), `DF_SELECT` (once, one workgroup: merges the parts into the top 16 per position, then `k_df_selector_greedy_iq` or `k_df_selector_tree_iq`, including the pair term), `DF_CTX` (two stages: the `df_fc` product and norm; then the five layers' key and value products and stores). The drafter's products use `fp_rows_c8<8>`.

- [ ] **Step 0: Audit.** Check this split against every launch of the two reference bodies; add the kinds' rows to the contract table. A barrier this list misses is reported before coding.
- [ ] **Step 1: Write the failing tests** `test_top16_ties_to_lower_id`, `test_selector_tree_matches_host_rule` (verify length and `TreeSpecIQ` for chosen confidences), `test_ctx_commit_window_slides_at_2048`, `test_draft_reads_no_target_state` (the model's `FpState` target pointers are null), `test_draft_program_is_43_stages`.
- [ ] **Step 2: Push; `host-cpp` fails.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: CI green.**
- [ ] **Step 5: Commit** `git commit -m "Add fast-path drafter stages"`.

### Task 65: Commit and lazy commit (CI; parallel with 64; after 52, 53, 57)

**Files:** Create `csrc/amd/fast/fp_commit.hpp`, `tests/amd/test_fp_commit.cpp`. Modifies the three shared files.

**Interfaces:** Mirrors `commit_verify_state_body`. Kinds `CM_GDN` (direct commit from `gdn_save`, or the flush when there is no path), `CM_CONV` (GDN conv state from `gdn_save`, PLE conv state from `ple_gvn`, `ple_prev`), `CM_KV` (compaction along the accepted path), `CM_IDX` (indexer groups and tail from `idx_save`). Host: `struct FpPending { uint8_t n, buf; int8_t path[8]; }`, `void fp_pending_set(FpPending&, int T, int n_acc, const int8_t* path)` (decision 10: lazy only when T is at most 8), `void fp_pending_apply(const FpPending&, FpStep&)`, `bool fp_must_flush(FpFlushWhy)` with `enum FpFlushWhy { SNAPSHOT, TRACE_HASH, PREFIX_CACHE, REQUEST_END, STATE_DUMP }`. Its first step adds the kinds' rows to the contract table.

- [ ] **Step 1: Write the failing tests**

```cpp
void test_lazy_equals_eager_over_rounds();    // 50 random rounds, chains and trees: state after flush == eager commit each round, bit for bit
void test_pending_never_exceeds_8();          // 50 rounds accepting 8: n stays 8, the buffer index alternates
void test_every_flush_reason_flushes();       // each FpFlushWhy leaves n == 0 and the state written
void test_burst_accept_commits_directly();    // T = 16..128, accepting 1..128: pending applied by the pass, then CM_GDN; n == 0 after
void test_cm_gdn_runs_before_cm_conv();       // the program's deps; a swapped order changes the state
void test_kv_compaction_follows_tree_path();  // rows of rejected nodes are not kept; accepted rows land at pos..pos+n
void test_idx_commit_equals_nospec_keys();    // groups ended in the accepted path equal the keys nospec writes
void test_offsets_at_position_1048575();      // CM_KV and CM_IDX, both KV modes
```

- [ ] **Step 2: Push; `host-cpp` fails.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: CI green.**
- [ ] **Step 5: Commit** `git commit -m "Add fast-path commit and lazy commit"`.

### Task 66: Programs and seam, part 2: rounds (CI)

**Files:** Modify `csrc/amd/fast/fp_program.hpp`, `fast_path.hpp`, `csrc/engine_iq.cu`, `tests/amd/test_fp_program.cpp`, `tests/amd/test_engine_flags.sh`.

**Interfaces:** Produces `fp_build_draft`, `fp_build_commit(int T, int n_acc, bool tree, bool lazy)`, and `FastPath::draft(int ctx_len, hipStream_t)`, `commit(int T, int n_acc, const int8_t* path, int base_pos, hipStream_t)`, `df_commit_ctx(int n_tok, int base_pos, int skip, hipStream_t)`, a real `flush`. `forward` applies the pending rows to each step. Engine: dispatch `dflash2_draft_body`, `dflash2_commit_ctx`, `commit_verify_state_body`, `dump_logits`, `profile_step_latency`; call `flush` at every `FpFlushWhy` site; with `--trace`, flush before each record; `--trace-draft` on both paths.

- [ ] **Step 1: Write the failing tests** `test_commit_program_runs_after_verify_reads`, `test_lazy_commit_is_5_stages_and_direct_6`, `test_draft_program_has_no_target_state_dep`, `test_burst_programs_use_w16` (T = 16, 32, 64, 128), `test_tree_program_carries_parents_and_depth`; flag cases: `--amd-path fast --mode hybrid`, `--dump-logits` and `--trace-draft` are accepted.
- [ ] **Step 2: Push; CI fails.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: CI green.**
- [ ] **Step 5: Commit** `git commit -m "Add fast-path rounds to the seam"`.

### Task 67: M2 home runs (home)

- [ ] **Step 1:** `fast-kernels` (now with the draft and commit kinds).
- [ ] **Step 2:** `fast-invariance`. Expected: every position equal.
- [ ] **Step 3:** `gate-a --path fast --quick` (short, 10K and 20K prompts). Expected: 0 mismatches for `dflash2` and `hybrid` against `nospec`.
- [ ] **Step 4:** `fast-replay --quick`. Expected: `compare`, `snapdiff` and `draft` pass.
- [ ] **Step 5:** `r9 --path fast` is not added; tokens per round come from the Gate A logs. Report them beside the reference's R9 figures, and the round time against 9.20 ms with the stage count. A miss is a result.

### Task 69: The GDN chunk form (CI; parallel with 64, 65)

**Files:** Create `csrc/amd/fast/fp_pf_gdn.hpp`, `tests/amd/test_fp_pf_gdn.cpp`. Modifies the three shared files.

**Interfaces:** Same five steps as Tasks 51 to 57, with `test_ref_is_deterministic` in place of the invariance test. Kinds `PF_GDN_PREP` (32 heads x chunks of 64: conv and SiLU in its prologue, then the WY factors; mirrors `k_pf_gdn_conv1d_silu_par_iq` and `k_pf_gdn_wy_prep_iq`) and `PF_GDN_OUT` (mirrors `k_pf_gdn_wy_state_and_out_iq`; writes `core`, `core_ss` and the state). They replace `GDN_CORE` in a prefill chunk of 64 tokens or more. Its first step adds the rows to the contract table and the WY buffers, sized by `pf_chunk`, to the scratch list.

Tests: `test_state_close_to_sequential` (relative difference at most 1e-4 against `GDN_CORE` on random chunks of 64 to 2,048; a proposal); `test_chunk_of_one_equals_decode`; `test_chunk_boundaries_do_not_change_bits` given the same chunk-64 grid; `test_pending_rows_applied_first`.

### Task 71: Seam, part 3: prefill, and M3 (CI, then home)

**Files:** Modify `csrc/amd/fast/fp_program.hpp`, `fast_path.hpp`, `csrc/engine_iq.cu`, `tests/amd/test_fp_program.cpp`.

**Interfaces:** Produces `fp_build_prefill(int B, int pos, bool is_last, const FpDims&, FpStage*, int cap, int* sync_after, int* n_sync)` and `FastPath::prefill_chunk(int B, int pos, bool is_last, hipStream_t)`. The chunk is a chain step that writes state: the decode kinds with `W = 16`, `MOE_GU` by expert, QSA in query tiles of 64, `PF_GDN_*` for the recurrence, the head only on the last chunk. `sync_after` lists the stages decision 11 syncs behind. The engine's chunk loop dispatches to it, with its `dflash2_commit_ctx` call. Timers around the `PF_GDN_*` and QSA launches give `nongemm_ms` per chunk (C31).

- [ ] **Step 1: Write the failing tests** `test_prefill_program_has_no_head_before_last_chunk`, `test_prefill_syncs_each_layer_and_every_8_query_tiles`, `test_prefill_chunk_sizes` (256 to 8,192 as `pf_chunk_valid`; a chunk over `dims.pf_chunk` is refused), `test_prefill_flushes_pending_first`, `test_prefill_uses_decode_kinds_but_gdn`, `test_prefill_dense_below_2051_has_no_scoring`.
- [ ] **Step 2: Push; `host-cpp` fails.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: CI green.**
- [ ] **Step 5: Commit** `git commit -m "Add fast-path prefill to the seam"`.
- [ ] **Step 6 (home, M3), in order:** `fast-kernels`; `fast-prefill`; `gate-a --path fast` (full board with 128K, 246K and 500K); `fast-replay`; `gate-b --path fast`; `h2h` run 1. Expected: Gate A 0 mismatches; `compare` passes; Gate B within 2 problems of the reference per suite and at least 148/164 on the IQ3_XXS track. Speeds are reported against the floor table with their logs.

### Task 72: Bytes and rate per stage in `fpk` (CI, then home; after 47a)

Collector C34, rule K13, decision 13. Built before the stage tasks, so each of them fills its own `bytes` hook.

**Files:** Create `csrc/amd/fast/fp_bw.hpp`, `tests/amd/test_fp_bw.cpp`. Modify `csrc/amd/checks_fp.hpp`, `tools/amd/probe_report.py`, `tests/test_amd_probe_report.py`, `tools/amd/run.py` (`cmd_fast_kernels` only), `tests/test_amd_run_subcommands.py`.

**Interfaces:**

- `FpKindInfo` gains `uint64_t (*bytes)(const fp::FpCase&)`, null when not counted. Every row gets a null until its stage task fills it.
- `fp_bw.hpp`: `struct FpBw { double gbs, gbs_net, share; bool ok; };` and `Q4AMD_FN FpBw fp_bw(uint64_t bytes, double stage_us, double empty_us, double stream_gbs)`; `ok` is false when the net time is not positive. `inline const char* fp_bw_class(double share)` returns `ok`, `work` or `miss` at 0.90 and 0.75. `inline int fp_bw_copies(uint64_t bytes, uint64_t free_bytes)`: copies of the stage's weights so that they total at least 512 MiB, at most half of free VRAM, at least 2.
- Device: `k_amd_fp_bw_stream` (128-bit loads over one copy, XOR-folded so the loads are kept) and `k_amd_fp_bw_empty` (the same grid, returns at once). Both zero scratch.
- `fpk`: for each kind with a `bytes` hook, at T = 1 and 8: build the case, make the copies, run the stage once per copy with the weight pointers moved by `fp_relocate`, and take the median stage time; then the empty kernel on the same grid, then the stream kernel over the same copies. Metrics as in "Shared formats".
- `k_amd_fp_probe_tab16`: a 16-entry code table held in two 64-bit registers, selected by shift and mask. `probe_report.report` gains the key `has_vperm`: whether `v_perm_b32` appears in that kernel's listing. It is recorded for B28, not judged.
- `fast-kernels`: `results.bw` lists the kinds by lost time (`stage_us - bytes / stream_gbs`), largest first, and the verdict `bw` is `miss` if any kind is `miss`, else `work` if any is `work`, else `ok`; `no_data` when no kind has a hook. It never changes `status`.

- [ ] **Step 1: Write the failing tests**

```cpp
void test_bw_net_takes_off_the_empty_stage();       // 10 MB in 20 us with 4 us empty: gbs 500, gbs_net 625
void test_bw_not_ok_when_net_time_is_not_positive();
void test_bw_classes_at_0p75_and_0p90();            // 0.749 miss, 0.75 work, 0.90 ok
void test_bw_copies_pass_512_mib_and_fit();         // 9.6 MB stage: 56 copies; capped at half of free VRAM; never under 2
void test_null_bytes_hook_is_not_counted();
```

```python
class FastBw(EngineBase):
    def test_fast_kernels_lists_kinds_by_lost_time(self):
    def test_fast_kernels_bw_miss_does_not_fail_the_run(self):     # bw_class miss -> status ok, verdict bw == "miss"
    def test_fast_kernels_bw_no_data_without_hooks(self):
class Probe(unittest.TestCase):
    def test_report_has_vperm_true_and_false(self):
```

- [ ] **Step 2: Push; `host-cpp` and `python` fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: CI green.** The two new kernels and the probe show zero scratch.
- [ ] **Step 5: Commit** `git commit -m "Report bytes and rate per stage in fpk"`.
- [ ] **Step 6 (home, with M1):** `fast-kernels`. Read `results.bw` beside `stage_us`. The numbers go to B5 and B28.

### Task 73: Checks `streams` and `vmm` (CI, then home; parallel)

Collectors C35 and C39. Both are model-free and run in `day-one`.

**Files:** Create `csrc/amd/checks_streams.hpp`, `csrc/amd/checks_vmm.hpp`. Modify `csrc/amd/selftest_amd.cpp` (two includes and two rows of the check table), `tests/amd/test_selftest_cli.sh`, `tools/amd/run.py` (`cmd_day_one` and `_DAY_ONE` only), `tests/test_amd_run_subcommands.py`, `docs/amd/HOME_RUNS.md` (the `day-one` line names the two checks).

**Interfaces:**

- `static Res streams(Ctx& x)`. It reuses `Strm`, `Evt` and `Graph` of `selftest_amd.cpp`, as R2 does. Kernels: `k_amd_streams_read` (streams a slab; the grid is given) and `k_amd_streams_spin` (one workgroup, bounded arithmetic for about 2 ms). Two slabs of 256 MiB.
  - Half-width pair: both kernels at `occ_grid / 2`, each on its own slab. `serial_ms` on one stream; `two_ms` on two streams with one fork and one join event. `overlap = serial_ms / two_ms`.
  - Narrow beside full: `full_ms`, `narrow_ms`, `both_ms`. `narrow_hidden = 1 - (both_ms - full_ms) / narrow_ms`.
  - Event cost: 1,000 fork and join pairs around empty kernels against the same launches on one stream: `pair_us`.
  - The half-width pair again through `hipStreamBeginCapture` and `hipGraphLaunch`: `graph_overlap`, `graph_us` per launch against `direct_us`.
  - `equal`: the XOR folds match in every form. Medians of 20 runs. `max_launch_ms`.
  - `meets_1p5x`, `meets_hidden_0p8`, `meets_pair_20us`, `graph_ok` (`graph_overlap >= 1.5` and `graph_us <= direct_us`).
  - `pass` is `equal` and no launch over 250 ms.
- `static Res vmm(Ctx& x)`. The four calls (`hipMemAddressReserve`, `hipMemCreate`, `hipMemMap`, `hipMemSetAccess`) and their release calls are looked up by name at run time in the loaded HIP runtime (`GetProcAddress` on Windows, `dlsym` elsewhere), with our own declarations. So the check builds against any SDK.
  - `supported` is false, with `reason`, when a symbol is missing or a call returns not-supported. That is a result: `pass` stays true.
  - Otherwise: reserve 6 GiB of addresses; find `granularity`, the smallest of 64 KiB, 2 MiB and 32 MiB that `hipMemCreate` accepts; map 64 steps of 32 MiB, timing each (`grow_ms_p50`, `grow_ms_p99`); a kernel writes a pattern across each boundary and a second kernel reads it back (`equal`); the base address is read before and after (`addr_stable`); a mapped 256 MiB span streams against a plain `hipMalloc` slab (`stream_ratio`); unmap and release, then `usage_returned` from DXGI (null off Windows).
  - `meets_all`: `supported`, `equal`, `addr_stable`, `stream_ratio >= 0.97`, `grow_ms_p99 < 20`, and `usage_returned` not false.
  - It allocates 2 GiB at most and frees it. `pass` is false only on unequal data, a moved address or a launch over 250 ms.
- `day-one`: both checks join the selftest list. `_DAY_ONE` gains `("streams", "streams", ...)` as keep only when `meets_1p5x`, `meets_hidden_0p8` and `meets_pair_20us` all hold; `("streams_graph", "streams", "graph_ok")`; `("vmm", "vmm", "meets_all")`. A selftest without the checks gives `no_data`, as for the others.

- [ ] **Step 1: Write the failing tests.** CLI: `streams` and `vmm` are listed, print one JSON line each, and refuse without a device.

```python
class DayOneR3(EngineBase):
    def test_day_one_runs_streams_and_vmm(self):
    def test_streams_keep_needs_overlap_hidden_and_pair(self):    # any one false -> drop
    def test_streams_graph_is_its_own_verdict(self):
    def test_vmm_unsupported_is_drop_not_a_failed_run(self):
    def test_old_selftest_gives_no_data_for_both(self):
```

- [ ] **Step 2: Push; `hip-selftest` and `python` fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: CI green,** zero scratch for the new kernels.
- [ ] **Step 5: Commit** `git commit -m "Add the streams and vmm checks"`.
- [ ] **Step 6 (home, first session):** `day-one`. The verdicts `streams`, `streams_graph` and `vmm` pick B29 and B33.

### Task 74: Offline measures `kvrot`, `trim` and `rowset` (local, then home; parallel)

Collectors C36 (its offline half), C37 and C38. Python stdlib only. They read what the reference path writes, so they need no fast-path kernel.

**Files:** Modify `tools/amd/offline.py`, `tests/test_amd_offline.py`, `tools/amd/run.py` (`cmd_offline` only), `tests/test_amd_run_subcommands.py`.

**Interfaces:**

- `had256(v)`: 256 floats in place. Eight stages, half-width 1, 2, 4 to 128; in each stage the pairs `(i, i + h)` in ascending `i`; each result rounded to FP32 with `_f32`; then every value times 1/16. This order is the contract B30's `fp_had256` must copy.
- `kv_rot(snapshot_path, sample=4096, seed=0)`: reads the header with `trace.read_snapshot_header` and refuses a snapshot whose KV mode is not BF16. It samples K and V rows of one head (256 values) across layers and positions. Each row is quantised three ways by the reference's rule (blocks of 32; scale `amax / 7` or `amax / 127`; round to nearest even; clamp to 7 or 127): INT4, INT4 after `had256` (and rotated back after dequantising), INT8. Returns per plane (`k`, `v`) the median and p99 relative RMS error of each, `ratio = int4h / int4` on the medians, and the verdict `kvrot`: `keep` when one plane's ratio is at most 0.85 and neither is above 1.0; `no_data` under 1,024 rows.
- `trim_sim(records, cost, folds=None)`: `cost` is `{"t1_ms", "t8_ms", "draft_ms", "commit_ms"}`. `step[n]` is `(t8_ms - t1_ms) / 7` for every n (linear; assumed). `rate` is the log's tokens per round over the full round time. Trees are rebuilt from the candidate rows as `build_union` does, adding a node only while its path probability is at least `rate * step[n]`. Accepted tokens come from `verify`. Greedy rounds only. Returns tokens per millisecond for the full tree and the trimmed one, `gain`, mean nodes, and the verdict `trim` at 3%, per domain.
- `rowset(records, steps, sizes=(4096, 32768, 98304), ctx_cap=512, static="ids")`: for each S, the fixed part is ids below S (or the S most frequent of the fit fold with `static="freq"`, which is the old shortlist). Four arms: fixed only; plus up to `ctx_cap` most recent distinct context ids outside it; plus the previous verify's top 64; plus both. Per arm `lost_share` as `shortlist_coverage` counts it. `recovered_share` is the fixed-only loss minus the with-context loss at S = 98,304. Verdicts: `rowset_ctx` keep at `recovered_share >= 0.005`; `rowset_small` keep with the smallest S whose best arm has `lost_share <= 0.0065`, named in the result. `shortlist_coverage` stays as it is.
- CLI verbs `kvrot`, `trim` (with `--cost <json>`) and `rowset`.
- `cmd_offline`: one more reference run, `--kv bf16 --max-seq 32768` on the 16K prompt with `--snap-save`, then `kvrot`; one `--profile-step` run whose T=1, T=8, draft and commit times are parsed into the cost file, then `trim` on code and chat; `rowset` on the code and chat logs it already writes. The four new verdicts join `verdicts`. A missing log is `no_data` for its verb, as now.

- [ ] **Step 1: Write the failing tests**

```python
class KvRot(unittest.TestCase):
    def test_had256_twice_is_identity_within_2_ulp(self):
    def test_had256_of_one_spike_is_flat(self):                 # e_0 -> 256 values of 1/16
    def test_rotation_helps_a_spiky_row_and_not_a_flat_one(self):  # ratio < 0.85 on one outlier per block; about 1.0 on uniform noise
    def test_quant_rule_matches_reference(self):                # amax/7, ties to even, clamp, zero row
    def test_refuses_a_non_bf16_snapshot(self):
    def test_no_data_under_1024_rows(self):
class Trim(unittest.TestCase):
    def test_zero_cost_keeps_the_full_tree(self):
    def test_high_cost_trims_to_the_first_node(self):
    def test_gain_on_low_acceptance_rounds_and_none_on_full_accepts(self):
    def test_sampled_rounds_are_skipped(self):
class RowSet(unittest.TestCase):
    def test_context_rows_recover_an_out_of_head_id(self):
    def test_cap_keeps_the_most_recent_512(self):
    def test_s_98304_fixed_only_equals_c18_count(self):         # misses == accepted ids at or past 98,304 outside the tail
    def test_freq_static_at_4096_equals_shortlist_coverage(self):
    def test_smallest_passing_s_is_named(self):
class OfflineR3(EngineBase):
    def test_offline_adds_the_bf16_snapshot_run_and_kvrot(self):
    def test_offline_parses_profile_step_into_the_cost_file(self):
    def test_offline_missing_snapshot_is_no_data_for_kvrot_only(self):
```

- [ ] **Step 2: Run** `python -m unittest tests.test_amd_offline tests.test_amd_run_subcommands -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `python -m unittest discover -s tests -v`. Expected: OK but the known errors.
- [ ] **Step 5: Commit** `git commit -m "Add the kvrot, trim and rowset offline measures"`.
- [ ] **Step 6 (home, with the reference path):** `offline`. The verdicts `kvrot`, `trim`, `rowset_ctx` and `rowset_small` pick B30, B31 and B32.

## Order and parallel work

| Group | Tasks | Notes |
|---|---|---|
| 0, side by side | 47a, 48a | both cut from `amd/p2-t48`; no file in common |
| 1 | 49 | needs 47a and 48a |
| 1, side by side | 58, 61 (after 47a); 59, 60 (from the start); 63 (after 60) | nothing in common. All built |
| 1b, side by side, first at home | 72, 73, 74 | cut from `amd/p2`. They share `tools/amd/run.py` and `tests/test_amd_run_subcommands.py`, one function and one test class each; 72 and 73 share no C++ file (`checks_fp.hpp` against `selftest_amd.cpp`). 72 merges before group 2 starts |
| 2, side by side after 49 and 72 | 50, 51, 52, 53, 54, 55, 56, 57 | share only their own lines of `fp_stubs.hpp`, `checks_fp.hpp` and the scratch list |
| 3 | 62 | the only task editing `engine_iq.cu` in M1; then the M1 home runs |
| 4, side by side | 64, 65, 69 | 65 after 52, 53 and 57 |
| 5, chain | 66, 67, then 71 | `engine_iq.cu`, `fp_program.hpp`, `fast_path.hpp` |

Up to three implementers in group 1b, eight in group 2 and three in group 4. Only Tasks 62, 66 and 71 touch `engine_iq.cu`, and they run one after another. Tasks 73 and 74 block nothing in Wave A; only their verdicts are waited for, by Wave B.

## Wave B: decision table

A row is built only when its verdict arrives. `no_data` never builds; the run is repeated. Sources: `risk` (R checks), `day-one`, `experiments`, `offline`, `tree-log`, `check-model`, and this plan's `fast-kernels`.

| # | Verdict or measurement | Keep / pass | Drop / fail |
|---|---|---|---|
| B1 | R1b (`risk`): zero aborts, resets and checksum errors, no step over 50 ms | Build the tape launcher (task below). It becomes the decode harness | The standalone launcher stays (D1(b)). HumanEval and raw are restated from R1's launch cost times the stage counts of decision 7. B3, B4 and B17 are dropped (spec 3B) |
| B2 | `handoff`; `fresh` | `handoff` keep: rule K7's form in B1 (one acquire, then plain loads, 128-bit loads included). `fresh` keep: fresh scratch blocks as an option, judged again on round time | `handoff` drop or `no_data`: every shared load in B1 is a per-word device-scope load, as the built tape does |
| B3 | `n2` (R1m: p99 under 100 us, p99.9 under 120 us, zero stale reads, zero aborts) and R3a, after B1 | Round train with the host mailbox: draft, verify, accept and commit on one tape; `mbox_*` with `DeviceSysAtomics` on every call; one request outstanding; layer 0 double-buffered. The accept stage writes `n_pending`, `pend_buf` and `pend_path` to a device word that `GDN_CORE` reads after its acquire (rule K5, revision 5); test: the tape's state equals the host-carried form, bit for bit | Two syncs per round stay. A VRAM PLE row cache only on the owner's word |
| B4 | `n1_tape` (25% less wall time at 192 workgroups); `n1_touch` (1.3x); router recall at least 80% | LOAD tasks on the tape: own-tile form on `n1_tape`; touch form on `n1_touch` (not with B10); the expert predictor only with recall | Not built |
| B5 | `stage_us` from `fast-kernels` and `fast-smoke` (C1) | At most 5 us: merges below ten per GDN layer, one per task, each judged on round time; every one re-reads weights or narrows a stage ("Not settled", item 1). Between 5 and 8: the same, and the owner sees the restated round | Above 8 us: the decode floors are restated before more decode work |
| B6 | `fewcol` (best exact primitive at 6.4 T MAC/s useful, 4 columns) | In bursts and prefill, experts with 8 or fewer tokens go to `fp_rows_c8`, the rest to `w16` (rule K9) | Bursts keep `w16` tiles for every expert; the peak floor is restated |
| B7 | `lut` (1.10x in-register decode) | A pre-signed 16 KiB LDS table variant of `fp_rows_c8` for IQ3_XXS; test: bits equal `fp_row_chain` | Not built |
| B8 | `dot2acc` and `k9_dot2`, both keep | dot2acc chains in `fp_rows_c8`, mul and add per column as Task 36 found; test: bits equal the `sudot4` body | Not built. Either one alone is a drop |
| B9 | `exact_prefill_goal`, with `nongemm_ms` from `fast-prefill` (C31, bar 25.5 ms per 2K chunk) | `stretch`: tune `w16` (rules K1 to K3); a prefill `MOE_GU` with the LDS-held intermediate and longest-first queues; a one-split prefill attention; then `PF_GDN_*`, all against 25.5 ms. For `PF_GDN_PREP`: one prepare per key head serving its two value heads, and chunk stripes sized to stay in the 96 MiB cache (spec 3C; prefill only, judged by `fast-prefill` and Task 69's 1e-4 bound). Each keeps decode's bits or is judged by `fast-prefill`. `gemm_go_10` keep counts only if `nongemm_ms` is at most 17 | `short`: the prefill floor is restated to the measured rate and the owner decides. `stop`: the same, with the WMMA peak. No lossy arm is taken |
| B10 | `f16_arm` (1.10x the int8 form); `k9_f16`; `ring` | The FP16-activation prefill arm with the per-tile overflow guard, then a Gate B run that must hold 148. With `k9_f16` drop the primitive is fixed per tensor. `ring` keep: the ring variant | Not built |
| B11 | `n8` (R11c within rate, second pass under 5%), then overflow under 2% (C12) on real keys from `--dump-idx` | Threshold-carry in `QSA_SCORE` and `QSA_PICK`: cap 4,096, overflow takes the full pass, all window tokens use the committed threshold; test: equals `topk512_exact` for any `t0` | The full exact pass stays |
| B12 | `overlap` (C30) and `sel_overlap` from `fast-replay`: median overlap with the reference's bin rule | 90% or more: the [Call] stands | Under 90%: the owner is told before Phase 3; the needle test and long-context Gate B decide. If they fail: the bin rule of spec 1.5 as one host function and the `QSA_PICK` body |
| B13 | `pq` (10% or less at about 250K) | Certified indexer search in front of `QSA_SCORE`, bounds rounded outward | Not built |
| B14 | `kvunion` (50% or less) | Union gather in `QSA_ATT`; each node keeps its own item order and splits | Not built |
| B15 | `n5` (hashes and first-token logits equal), then C13 (prefill, decode, second prefill) | Layer-39 elision per token in `fp_build_prefill`; off for logprobs and echo | Not built |
| B16 | `union` (3% more tokens per ms on code or chat) | Union-priced term in `DF_SELECT`; drafts only | Not built |
| B17 | `anchor` (0.30 on code or 0.50 on chat at K = 4), after B1 | Draft under the verify tail | Not built |
| B18 | `tree-log` oracle (5% or more on code); `miss_depth_hist` | A trained re-rank head (its own plan); a top-20 head. The shortlist head and C18 moved to B32 in revision 3 | Each not built |
| B19 | `ntload`; `phase`; C33 `tmac_s` | Nontemporal loads for once-per-step weight streams in `fp_prod.hpp`; expert start phases; a lane-order repack inside the block, with its own decode and a bits-equal test | Not built |
| B20 | `affinity`; `setprio`, then the C9 sweep (10% more T MAC/s) | Shader-array affinity for `MOE_GU` by expert; priority ping-pong | Not built |
| B21 | `n4` (15% over IU8 on streamed data) | Nibble-split IU4 for the Q4_0 drafter and 4-bit KV attention | Not built |
| B22 | `paging`, `paging_1m`, and the need and use the fast load prints | Both keep: all-VRAM for the 512K INT8 default and for 1M INT4 | A drop is re-read against the printed need. If it still does not fit: 1M stays opt-in and unproven, and tiered KV (technique 15) gets its own plan |
| B23 | R9 (`r9`): chat at least 2.2 and code at least 3.0 tokens per round | DFlash2 stays the drafter | Below: MTP (D10) gets its own plan in Phase 2. Chat below 1.8: MTP first, and the budget is redone |
| B24 | R3a | With B3: the embedding is read through the mapped pointer | Staged rows stay, as built |
| B25 | `check-model` PLE type; `classes` | PLE type Q4_0: the host loader's `PLE_FMT_Q4_0` (old Task 17); the fast kernel already reads it. A dense type outside Task 48a's set (IQ2_XXS, IQ2_XS, IQ2_S, IQ1_M): its `fp_dec_blk` case and tests | Nothing |
| B26 | `primeq`: IU8 WMMA or `sudot4` differs from the host | | A failed check. Stop and tell the owner: decision 3 rests on it |
| B27 | `frames` `safe_ms` and `event_flush_ms` | Launch length for the tape and for merged prefill groups is at most `safe_ms`. The event flush replaces prefill's per-layer sync only if a run with it shows no group over 250 ms | Under 16 ms: one layer per sync stays in prefill |
| B28 | `bw` from `fast-kernels` (C34): a kind in class `miss` or `work`, largest lost time first | One lever per kind and commit, in `fp_dec.hpp`, `fp_prod.hpp` and the kind's header: the two-register table for 16-entry codes (`fp_dec_tab16`); shape and type as template constants; rows per task in `fp_grid` swept at home (`fpk --rows <n>`); a variable permute only if `has_vperm`. Tests: `test_tab16_equals_fp_dec_blk` (every code, IQ4_NL and IQ4_XS), bits equal `fp_row_chain`, `test_grid_matches_contract` updated with the new rows per task, zero scratch. A lever is kept at 5% more `gbs_net` for its kind and twice the run-to-run noise | Every kind `ok`: nothing. A lever under 5%: reverted |
| B29 | `streams` keep (Task 73: overlap 1.5x, narrow hidden to 80%, 20 us or less per pair). Matters only while the standalone launcher is the harness, so first if B1 drops | `fp_side_mark(FpStage*, int n, uint8_t* side)` in `fp_program.hpp`: a stage is a side stage when no later main-chain stage before its join depends on it; in Wave A's programs that is `PLE_KV`, the commit stages beside the next draft, and `DF_CTX`'s product stage for all window nodes (its store stage waits for the accept). `fp_run_two_stream(...)` in `fp_launch.hpp`: side stages on stream 2 between a fork and a join event taken from `dep[]`; `--amd-streams 1\|2`, default 1 until a home run passes. Tests: `test_side_marks_are_the_listed_stages`, `test_two_stream_order_respects_every_dep` (host model, any interleaving), `test_one_stream_equals_two_streams` on every program; home: `fast-invariance` and `gate-a --path fast --quick` equal with 1 and 2, round time reported. Graph capture is used only with `streams_graph` keep and R2 equal | One stream stays. On the tape nothing is needed |
| B30 | `kvrot` keep (Task 74), then the owner's word that the 1M mode may change format | KV mode 3, `--kv int4h` (decision 14, spec technique 24). `fp_math.hpp`: `Q4AMD_FN void fp_had256(float v[256])` in the order of `offline.had256`. `fp_qsa.hpp`: K after norm and RoPE, V and q rotated in `QSA_IN`; the output rotated back in `QSA_MERGE` before the gate. `fp_pack.hpp`, `defaults_amd.hpp` (`fp_kv_pick` takes mode 3 only from the flag), `snap_trace.hpp` (mode 3 in the header; a mode mismatch is still refused), `engine_iq.cu` (the flag, inside `#ifdef Q4_AMD_HIP`; with `--amd-path ref` it is an argument error), `tools/amd/trace.py` (`kv_err`: worst and median top-64 logit difference of a fast run against a reference INT8 trace it followed after prefilling the prompt itself), `tools/amd/run.py` (`gate-a` and `gate-b` take `--kv int4h`; `fast-kvrot` runs `kv_err` for INT4 and `int4h` at 128K and 246K). Tests: `test_had256_matches_offline_order`, `test_rotate_twice_within_2_ulp`, `test_rotated_dot_equals_plain_within_bound` (quantisation bypassed), `test_mode3_rows_are_288_bytes_per_head`, `test_rotation_is_batch_invariant`, `test_snapshot_mode3_refused_by_mode2`. Home, in order: `fast-invariance` and `gate-a --path fast` in mode 3 (0 mismatches); `fast-kvrot`; `gate-b --path fast` in INT8, INT4 and `int4h` with the needle at 256K and 512K, and at 1M on the 1M profile. Keep as the 1M mode's format when `int4h` is within 2 problems of INT8 per suite, at most 1 below INT4 on any suite, passes every needle INT4 passes, and its median `kv_err` is at most 0.9 of INT4's. The 512K INT8 default does not change | Not built, or built and left as a flag nobody defaults to. INT8 rotation is not built |
| B31 | `trim` keep (Task 74: 3% more tokens per ms on code or chat), compared with `union` (B16): the larger gain is built, not both | Cost-table stop rule in `DF_SELECT` (`fp_draft.hpp`): `--df-cost <file>` holds `rate` and `step[7]`, written by the home run and fixed for the process (rule K16); greedy only, sampling keeps the full tree; no file means the full tree. Tests: `test_no_cost_file_is_the_full_tree`, `test_stop_rule_matches_offline_trim_sim`, `test_sampling_ignores_the_cost_file`, `test_same_inputs_same_tree_across_runs`; home: `gate-a --path fast` with the file (0 mismatches) and tokens per ms beside the run without it | Not built |
| B32 | `rowset_ctx` keep (recovers 0.5% or more); `rowset_small` keep (lost share 0.65% or less at a smaller S) | `rowset_ctx`: a per-request part in `DF_HEAD` (`fp_draft.hpp`): the host lists up to 512 most recent distinct context ids outside the fixed head (`fp_ctx_rows` in `fast_path.hpp`, `--df-ctx-rows <n>`, default 0), the stage scores them from the full lm_head rows through `fp_rows_c8`, and `DF_SELECT` merges them as one more part, ties to the lower id. `rowset_small`: the fixed head is built at the S the verdict names; `fp_plan` counts the smaller head. Tests: `test_ctx_part_scores_equal_full_head_rows`, `test_merge_ties_to_lower_id_with_ctx_part`, `test_ctx_list_is_recent_distinct_and_outside_the_head`, `test_zero_ctx_rows_is_todays_draft`; home: `gate-a --path fast` (0 mismatches), tokens per round beside the run without | Neither keep: the 98,304-id head stays as it is. `rowset` shows over 1% of rounds lost at S = 98,304 and the context rows do not recover them: the full head, +0.165 GiB (the old C18 rule) |
| B33 | `vmm` keep (Task 73) and `paging` keep | Demand-paged KV for the fast path (spec technique 27): `csrc/amd/kv_paged.hpp` with `struct KvPaged`, `bool kv_paged_reserve(...)`, `bool kv_paged_grow(KvPaged&, int need_tokens, uint64_t budget, std::string& err)` in steps of 65,536 tokens, buffers under the granularity mapped at load; the engine's KV, scale and indexer-key allocations go through it in fast mode with `--kv-paged`, inside `#ifdef Q4_AMD_HIP`; `forward` and `prefill_chunk` call `grow` before a step that passes the mapped limit, with no kernel in flight; `fp_plan` still requires the full need; a refused growth ends the request with `context limit: VRAM` and leaves the state intact; snapshot load maps up to its position first. Tests: `test_grow_steps_and_never_shrinks`, `test_grow_refused_over_budget_keeps_state`, `test_addresses_do_not_move`, `test_plan_still_needs_the_full_kv`, `test_snapshot_load_maps_to_cur_pos`; home: `fast-smoke` and `gate-a --path fast --quick` with the flag equal to without; `vram_used_mib` at a short context reported | The up-front sizing of decision 8 stays |
| B34 | The owner's word, with a logged set of real sessions | Cross-request ring (spec technique 28): host only, off by default, `ring=off\|cold\|warm ring_tokens=<n>` in every result line, refused when the server is bound off localhost, never warm in HumanEval, Gate A, Gate B or a floor figure (rule K15) | Not built. This is the expected outcome |

### Task B1: Tape launcher (CI, then home). Picked by R1b pass.

**Files:** Create `csrc/amd/fast/fp_tape.hpp`, `tests/amd/test_fp_tape.cpp`. Modify `fast_path.hpp` (`--amd-harness tape|standalone`, default `tape` once this passes at home).

**Interfaces:** Consumes `tape_claim`, `tape_wait`, `tape_publish` (`tape.hpp`), the `_wg` bodies, the programs. Produces `void fp_program_to_tape(const FpStage*, int n, TapeTask*, TapeState*)` and two kernels, `k_amd_fp_tape_c8` (decode kinds) and `k_amd_fp_tape_w16` (burst kinds), each a claim loop over a switch on `kind`. Rules:

- A stage waits on each of its `dep[]` in turn.
- Hand-off per B2. After `tape_wait`'s acquire, stage data is read with plain loads, 128-bit loads included (the ledger's carry). `--amd-handoff atomic` keeps per-word loads for debugging.
- Waits are bounded by `tape_wait` (20 ms of device time without progress). An aborted draft or verify is retried once. An abort in a pass that applies pending rows after layer 0, in commit, nospec or prefill fails the request (the [Call] of rule K5).
- Layer 0's post-pending write goes to a second 2 MiB buffer with a pointer swap at the end of the round.
- Commit stages run beside the next draft (rule K6); only `DF_CTX` comes before the drafter's attention.
- One step per launch. Never longer than B27 allows.
- The switch over 37 kinds is the VGPR risk. The first step is a spill report of the empty claim loop over the built bodies; if either kernel shows scratch, the tape is split into more kernels by kind group before anything else is written.

- [ ] **Step 1: Write the failing tests** `test_tape_equals_standalone_on_host` (HostAtomics, 1, 2, 7 and 16 worker threads, every decode program: outputs equal the standalone order, bit for bit; under TSan), `test_abort_before_layer1_leaves_state_untouched`, `test_abort_after_layer0_reports_commit_abort`, `test_layer0_swap`, `test_program_to_tape_keeps_every_dep`.
- [ ] **Step 2: Push; `host-cpp` fails.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: CI green**: zero scratch for both tape kernels; the workflow asserts `buffer_gl1_inv` then `buffer_gl0_inv` after the wait in their listings, as it does for the built tape.
- [ ] **Step 5: Commit** `git commit -m "Add the fast-path tape launcher"`.
- [ ] **Step 6 (home):** `fast-invariance` and `gate-a --path fast` with the tape, and at two workgroup counts. Expected: equal to the standalone results. Round and token times against 9.20 and 5.62 ms.

## Deferred, with reasons

| Item | Why |
|---|---|
| C6 prediction carry, C7 block-2 accepted length (techniques 9 and 11) | Each needs a host copy of the graft rule or a second draft pass. Technique 11 is expected at or below zero. Phase 3 |
| C14's rank-1 tree host test | T9 is killed; the test could only confirm it. The recurrence time, which matters for peak, is in `fpk` |
| Technique 14's other arms (4-bit activations, router-mass truncation), N7 and every lm_head bound, sensitivity requant | Lossy against a margin of zero, or parked in the spec |
| Fused top-64 for sampling (rule K12) | No floor metric samples |
| GDN prefill by WMMA triangular inverse (Carbon #7), Blelloch scan (T4) | Change the sum order; wait for C31 |
| The LDS-held MoE intermediate (technique 6) | Wave A stores the quantised `act` so that expert down can fuse with the sum and the combine. B9 |
| Elastic KV (L2), D5, a larger 3-bit share | Phases 3 and 4 of the parent |
| The reference path's collector flags on the fast path | Refused in fast mode until a Wave B row needs one |
| Making `fast` the default path | The owner's word, after M3 |
| The cross-request ring (technique 28) | No suite shows a gain and it invites warm-cache numbers. B34, on the owner's word |
| Rotation for INT8 KV | INT8 already holds Gate B. Only if B30 shows a gain and the owner asks |
| Verify costs learned from the clock while running | Rule K16: trees must replay. B31 reads a frozen table |
| A lazy fold of the GDN conv state | Saves one stage of 466 and adds registers to `GDN_CORE` |
| qwengine's DMTP drafter, relaxed speculation, 4-bit prefill activations, width-dependent kernels | Dropped in spec 3C |

## Not settled

1. **Stage count against the round floor.** The spec's 825 to 910 tok/s assumes 240 stages per pass. The audit gives 418, and 10 per GDN layer is the true dependency depth: every further merge re-reads weights or puts a whole vector in one workgroup. At 4 us per stage the round is 8.3 to 9.4 ms against 9.20. The 4 us is Caminus's Linux figure; `stage_us` (C1) measures ours, and B5 decides.
2. **Wave A's speed.** One Windows launch per stage, 466 per round, at R1's cost. Not known. Wave A is judged on correctness; its speed is reported.
3. **Bit-exact host and device.** Decision 2 rests on the build flags, on `fmaf`, and on correctly rounded divide and square root on the card. The first `fast-kernels` run decides. A kind that shows a difference gets a written bound in `max_ulp` or `max_q`, never a silent one.
4. **`fp_sincos` against the reference's `__sincosf`.** A new polynomial. Its error enters RoPE at up to 1M positions; `fast-smoke` and the needle test see it.
5. **The drafter's stage split** (Task 64) is read from the launch list, not from every kernel body. Its Step 0 audits it. The GDN recurrence's own norms and the WY kernels were not read line by line either; Tasks 52 and 69 do.
6. **Dense tensor types of the IQ3_XXS track.** Not in the repo. Nine integer types, F32 and BF16 load; IQ2_XXS, IQ2_XS, IQ2_S and IQ1_M are refused by name. `check-model` on the owner's file settles it (decision 12).
7. **The end of the context.** What the engine does with a window when `cur_pos + T` would pass `max_seq` was not traced. The fast path stops the process there; Task 62 reports what the reference does.
8. **The VRAM plan against the real load.** `fp_plan` mirrors the engine's allocations by hand; `FP_RUNTIME_MIB` is assumed. The load prints both figures and `fast-smoke` checks them.
9. **Two register risks.** The runtime type switch in the product bodies (Task 49 has the fallback), and `GDN_CORE` with pending rows, window, tree and write-back in one body (Task 52 reports its VGPRs).
10. **`BLOCK_OUT`'s prologue in bursts.** Every row-tile task redoes the GDN gate for its tokens. Small at T=8; at T=64 it may cost a few tenths of a millisecond per pass. `fpk` shows it; a gate stage of its own is the fallback, at +30 stages.
11. **A non-blocking flush** on the Windows HIP SDK is unverified (decision 11, B27).
12. **Proposed bounds:** per-layer `rel_rms` 1e-2, the `snapdiff` and `draft` thresholds (Tasks 60, 63), GDN chunk state 1e-4 (Task 69). They are tightened after the first on-card run.
13. **Wave B rows other than B1** fix files, rule and numbers, not TDD steps. Those are written when the verdict arrives.
14. **The home artifact.** The owner asked to hold the collectors merge until day one. `amd/p2` is cut from `amd/p1b`, so its artifact carries both; which artifact the first home session uses is the owner's call.

15. **Revision 3's bars are all assumed.** The `bw` classes (0.75, 0.90), the streams line (1.5x, 80%, 20 us), the `kvrot` ratio (0.85), the rotation's Gate B lines, the `rowset` share (0.5%) and the `vmm` line (0.97, 20 ms) come from arithmetic or judgement, not from a run. The first home numbers may move them.
16. **Cold bandwidth per stage.** Task 72 cycles weight copies so the cache cannot serve them. State and KV are single buffers and may still be cached, as they would be in a real step. Whether 512 MiB of copies is enough to defeat the 96 MiB cache is assumed.
17. **The Windows HIP SDK and virtual memory.** Task 73 finds the calls by name at run time. Whether they exist, and under those names, is not known here.
18. **Two streams on Windows.** R2 shows capture and replay give equal output. Nobody has shown overlap. If the driver runs streams one after another, B29 is never built and rule K6 stays tape-only.
19. **The cost file's inputs.** Task 74 parses `--profile-step` output. Its exact line format was not read for this revision; the task's first test pins it from a saved 4090 log (`benchmarks/multi_gpu/rtx4090/full_run.log:343-351`).
20. **`fp_gdn_col`'s signature** (Task 52) is a proposal. The reference's recurrence was not read line by line (item 5).
21. **Technique 25 against technique 5.** Both size the tree by cost. The plan builds one (B16 or B31). If both verdicts are keep and close, the owner sees both numbers.

## Review dispositions

Neon's review of revision 1 had no code access. Each finding was checked. Fixed in the text above and not listed here: scratch sizing (critical 1), the binding contract and pointers (3), joins (6), the lazy write-back (7), in-window groups (8b), the full VRAM budget, DXGI and the fitted KV choice (10), the min-term sign and Q8_0 range, tree depth and positions, the fixed splits and tree padding, score scratch and query tiles, the flush and the timer, `--allow-same-path`, `--amd-sel-from`, the argmax check, the drafter replay, `snapdiff` thresholds and prefill drift, Q4_0 PLE rows, `checks_fp.hpp` in file lists, 63 after 60, 61 after 47, and all six minors.

Rejected or narrowed:

- **Critical 2, in part.** `QSA_ATT`, `QSA_SEL`, `PLE`, `DF_BODY` and the prefill kinds did hide barriers and are split. `HC_DOWN`, `HC_UP` and the norms are not: a reduction that crosses tiles is finished by the consumer from per-tile partials (decision 2), so it needs no stage. `MOE_EXP`'s barrier is real and is removed by the fusion, not by a split. `PF_MOE` and `PF_QSA` are dropped, not split.
- **Critical 4.** Already built: `fp_<kind>_wg` is `template <int W>` (`task-47-report.md`).
- **Critical 5, narrowed.** That one decoder cannot read raw and repacked rows holds only for a lane-order repack. The layout chosen moves whole GGML blocks, and `fp_dec_blk` reads a block "wherever it sits" (commit `ad017bc`). Task 48a defines it before Task 49.
- **Critical 7, second half, narrowed.** Task 47 already had per-layer pending buffers. The gap was who fills them; the ping-pong pair fills them from `GDN_CORE` with no copy.
- **Critical 8a, direction.** A window crossing 2,051 never ran its later tokens dense: the step flag is set when any token is past the line (`engine_iq.cu`, `bool sparse = (cur_pos + T > 2051)`), and tokens below it get every group listed (`kernels_iq_sm86.cuh`, `k_qsa_topk_512grp_iq`: `valid_g <= GRP_BUDGET`), with the same items and split size as dense (`kernels_iq_w4.cuh`, `n_items` and `chunk` in `k_qsa_gqa8_f16tc_iq`). The per-token rule is now written down and tested.
- **Critical 9, other fix.** No gate is held in LDS at all. The intermediate is the quantised `act` in scratch, as the reference's `d_moe_inter_q8` between `k_moe_gu_silu_q8_t1` and `k_moe_down_t1`. Decode and prefill then share bits.
- **Critical 11, narrowed.** The risk is real and is restated. The count is 418 dense, not 450 to 600. The proposed fusion is taken.
- **Reserved speculative slots past `max_seq`.** Rejected. The KV buffers are the engine's, sized for exactly `max_seq` (`engine_iq.cu`, the KV cache loop), and snapshots carry that layout. Speculative rows sit at `pos0 + i` inside them, as in the reference (`store_pos = base_pos + b`).
- **32 KiB of top-512 candidates at T=8.** Rejected as stated. `QSA_PICK` is one workgroup per query and selects by radix passes over the score row; its LDS is a histogram.
- **Per-type wrappers in Wave A.** Not now. The switch is per row tile over specialised bodies; Task 49's spill report is the gate and names the fallback. The tape's VGPR budget is B1's first step.
- **`fpk` tolerances.** Float and int8 bounds are separate fields, but both are 0: the maths is bit-exact by construction (decision 2), following the engine's own `exp_neg_bitexact_f32`.
- **Task 64 before R9.** Kept in Wave A (decision 12).
- **`dep` as dead code if R1b fails.** Rejected. `test_deps_cover_scratch_reuse` checks scratch reuse for the standalone order too.
- **Stage tasks edit `fp_launch.hpp`.** They do not; its dispatch is generated from the kind list.
- **Five missing types could stop M1.** Narrowed: IQ3_S is added; the other four are refused by name and built on `check-model`'s word.

What Neon could not check: the engine picks sparse per step (above). The built helpers' signatures are in the two task reports. The reference's reductions were read for the hyper-connections, PLE, QSA and MoE; the drafter and the GDN kernels are "Not settled", item 5. CI compiles `csrc/amd/fast/` into `selftest_amd` since Task 47 and into the engine from Task 62, with the zero-scratch grep in both. The seam's completeness is Task 62's Step 0.

## Self-review

- **Spec coverage.** Rules K1, K9, K11: Tasks 48, 48a, 49. K3: 48a, 50. K2, K4: Task 49's `w16`, Task 55's by-expert mode. K5: Tasks 52, 65, B1. K6, K7: B1, B2. K8: Tasks 53, 54, 58. K10: Task 55. K12 and the GEN_S fix: Task 56. Top-512 [Call]: Task 54, B12. Int8 prefill [Call]: decision 6, Tasks 69, 71. Section 3B: the standalone launcher is Wave A itself. Parent seam list: Tasks 62, 66, 71. 10.1: Tasks 60, 63. KV decision: decision 8, Tasks 50, 59, 62. 250 ms and frames: decision 11, Tasks 61, 71, B27.
- **Ledger carries.** GEN_S: 56. Snapshot gating test: 59. 128-bit loads: B1. 288 MiB BLAS scratch: 59, 62. Trace additions: "Shared formats", 62, 66. C30: B12. C31: 71, B9. C33 and C1: `fpk` metrics. C4: 61. C12: B11. C13: B15. C15: 53, 65. C18: B18. C9: B20. PLE Q4_0 (old Task 17): 57, B25. R9 and MTP: decision 12, B23. 64-bit offsets: 47a, 53, 65. `NGRID_IQ1S`: 48a, 62.
- **Revision 3 coverage.** Spec technique 22 and rules K13, K14: decision 13, Task 72, the stage tasks' `bytes` hook, B28. Technique 23: decision 15, Task 73, B29. Technique 24: decision 14, Task 74 (`kvrot`), B30. Technique 25 and rule K16: Task 74 (`trim`), B31. Technique 26: Task 74 (`rowset`), B32; B18 trimmed. Technique 27: Task 73 (`vmm`), B33. Technique 28 and rule K15: B34, "Deferred". Rule K5's two details: Task 52's note, B3. The shared GDN prepare: B9. The owner's no-copy decision: the header and "Global Constraints".
- **Types.** `FpStage`, `FpStep`, `FpDims`, `FpCtx`, `fp_grid`, `fp_<kind>_wg` and `fp_ref_<kind>` are used with one spelling throughout. `FastPath` gains methods in Tasks 62, 66 and 71 and none is renamed.
