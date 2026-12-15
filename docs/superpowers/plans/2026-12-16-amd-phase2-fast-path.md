# qwen4_fast on RX 7900 XTX: Phase 2 Fast Path Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the fresh RDNA3 engine path for `qwen4_fast_amd.exe` that is meant to reach the RTX 4090 floor, in an order that never waits for an unmeasured result.

**Architecture:** The fast path is a mode of the AMD build (`--amd-path fast`), not a new binary. It reuses the engine's host side and its persistent state buffers, and brings its own weight layout, scratch and kernels under `csrc/amd/fast/`. Every stage is a `__device__` workgroup body with a thin `__global__` wrapper. A host-built stage list (the program) drives them. Wave A runs the program with one launch per stage (the parent's D1(b)). Wave B adds the one-launch tape (D1(c)) over the same bodies and the same program if R1b passes.

**Tech Stack:** C++17, HIP (ROCm 7.x, gfx1100, wave32), `sudot4` and IU8 WMMA builtins, Python 3.13 stdlib, GitHub Actions (`amd.yml`).

**Spec:** `docs/superpowers/specs/2026-12-15-amd-novel-techniques.md`, revision 4 (rules K1 to K12 in 3A, section 3B, the [Call]s in 1.5, K1 and K5, verdicts in 6, collectors in 7). Parent: `docs/superpowers/specs/2026-12-14-amd-7900xtx-port-design.md` (floor in 2, rules 1 to 6 in 6.2, tolerances in 10.1, Gate B in 10.2, KV decision in 9). Verdict names: `docs/superpowers/plans/2026-12-15-amd-phase1b-collectors.md`, Task 45. Repo rules: `AGENTS.md` section 7.

**Base:** branch `amd/p1b` at `9766ca2` (collectors, CI green). Every `engine_iq.cu` line number below is on that branch. Integration branch `amd/p2`. One branch per task, `amd/p2-t<N>`. Tasks continue at 47. Never push to `main`. This document lives on `amd/7900xtx-design`.

## Waves and milestones

- **Wave A (Tasks 47 to 71): build now.** Every outcome of the home and day-one runs needs these. No task reads a measured number.
- **Wave B: waits.** Each row of the decision table names the verdict that picks it.
- **M1:** one token through all 40 layers on the fast path, from a reference snapshot, inside the trace tolerances. After Task 63.
- **M2:** speculative rounds. Gate A inside the fast path. After Task 67.
- **M3:** prefill, the full Gate A board, Gate B, head-to-head run 1. After Task 71.

## Where each step is verified

- **local:** this laptop. `python -m unittest tests.<module> -v`. It compiles host C++ but cannot run it.
- **CI:** `amd.yml` on every `amd/**` branch. `host-cpp` builds and runs each `tests/amd/test_*.cpp` on g++ and cl. `hip-selftest` builds `selftest_amd` and enforces zero scratch on every `k_amd_*`. `hip-linux` builds the engine and runs `tests/amd/test_engine_flags.sh`. `python` runs the unit tests.
- **home:** the owner runs one `python -m tools.amd.run <subcommand>` and sends the directory back.
- **Reviews:** Gemini, one code review per milestone group (M1, M2, M3). CI is the gate between them.

## Global Constraints

- The floor (parent, goal 0): HumanEval DFlash2 780 tok/s; raw 178; peak 1,230; prefill 2K 12,069; 1M context with 4-bit KV; 148/164; Gate A 164/164. In this card's units: a round in 9.20 ms at 7.174 tokens; 5.62 ms per raw token; bursts of 32 and 64 in 13.55 and 20.31 ms; 2,048 tokens in 0.170 s.
- Gate A is token-exact inside the fast path. Gate B: within 2 problems of the reference on each suite, INT4 KV within 2 of INT8, needle at 256K and 512K, and 148/164 on the IQ3_XXS track.
- gfx1100 only. No hand-written assembly; builtins are fine. No driver or registry change. "No kernel may run longer than 250 ms."
- Every edit to an existing `csrc/` file is inside `#ifdef Q4_AMD_HIP`. `python -m unittest tests.test_nvidia_isolation` stays OK and its baseline is not regenerated. `csrc/engine.cu`, `csrc/metal/`, `ci.yml` and `build-release.yml` are never edited.
- New kernels are named `k_amd_fp_*` and show zero scratch. Decode kernels (`_c8`) report their VGPR count; the target is 96 or fewer, reported, not enforced.
- Device flags are those of `AGENTS.md` build command 6, unchanged. A `__shared__` array is never declared after a union body.
- Rule 5: arithmetic lives in `Q4AMD_FN` inline functions that compile as host C++. Each stage also has a plain host reference, `fp_ref_<kind>`.
- Rule 2: a token's result does not depend on the batch. One fixed order per product and per reduction, at every window size, in every slot.
- No BLAS on the fast path. The fast path never calls `matmul_iq`.
- Grids come from `occ_grid`, never from `multiProcessorCount` alone. A stage's LDS is at most 28 KiB per workgroup.
- `pass` is correctness only. One exception: a launch over 250 ms fails. A missed rate is a result, reported with its log.
- No number from CI is a performance result. Only saved home logs under `benchmarks/a2a_rx7900xtx_heretic_v3/` are quoted.
- Python is stdlib only. Code comments are one line. Commit messages are plain, no attribution lines.
- Network: `127.0.0.1` only. Never contact 172.27.48.154. No ping or scan.

## Design decisions this plan settles

**1. Where the fast path lives.** A start-up flag, `--amd-path ref|fast`, default `ref`. The parent's goal 7 asks for one executable and 6.2 asks for one weight layout per process; the flag gives both. `--caps` gains the token `fast`. With `fast`:

- Host code is shared as it is: GGUF reading, PLE rows, the nospec and speculative loops, sampling, the stdin protocol, trace and snapshot writers.
- Persistent state stays in the engine's own buffers (the 13 sections of `AMD_SECS`). Fast kernels read and write them in place. So snapshots, `amd_parts` and `prefix_cache.cuh` work unchanged (rule 1).
- Weights go through the fast loader into the fast layout. The reference repack, the reference scratch and the 288 MiB FP32 BLAS scratch are not allocated.
- The seam functions dispatch to `q4amd::fp::FastPath`. In fast mode `matmul_iq` stops the process with the tensor name, so a seam hole cannot pass a gate silently.
- KV modes 1 (INT8) and 2 (INT4) only. `--kv bf16` with `fast` is an argument error.

**2. Value formats follow the reference; sum orders are the fast path's own.** At every stage boundary the fast path stores what the reference stores: BF16 `hyper` and `mixed`, FP32 product outputs, Q8_1 activations (int8 in blocks of 32, one scale each) with the reference's scale formula. Each task names the reference kernels it mirrors; the implementer reads them for the element formulas. This keeps the 10.1 tolerances meaningful and protects the zero margin at 148.

**3. One product chain (rules K1, K9, K11).** For one token and one output row:

- the weight operand is the type's integer code; the activation is int8;
- each sub-block's integer sum is exact, so any exact primitive gives the same int32;
- then `acc = fmaf((float)sum, dw * xs, acc)`, sub-blocks in ascending order, `acc` starting at 0. Types with a minimum (Q4_K, Q5_K) add `fmaf((float)xsum, mw * xs, acc)` right after, with `xsum` the activation sub-block sum.

`iq3_row_int8` (built) is this chain for IQ3_XXS. Two bodies implement it: `c8` (`sudot4`, 1 to 8 columns sharing one decode) for T up to 8, and `w16` (IU8 WMMA, tiles of 16 tokens through a token list, activations in LDS by K-slice, weights decoded into registers) for T of 16 and more, bursts and prefill alike. They may be mixed by token count because both give exact int32 sums. FP16 WMMA and dot2acc are not used until `primeq` says so (Wave B).

**4. Batch invariance by design (Gate A).**

- Products: decision 3.
- Reductions (RMSNorm sums, quantise maxima, attention sums): one fixed tree per token, defined by `fp_tree_sum`: 256 lanes each add 8 consecutive values in ascending order, then 8 pairwise levels of adjacent lanes. Longer inputs repeat that per 2,048 and add the parts in ascending order.
- Routed experts: rule K10. Each (token, router slot) output has its own cell; cells are added in slot order 0 to 7, then the shared expert.
- Windows: every stage takes a parent array. A chain is `parent[i] = i - 1`. A tree node's result depends only on its ancestor path, so there is one code path for T=1, chains, trees and bursts.
- Attention: items in ascending position inside fixed splits; the same list dense and sparse (rule K8).
- Selection: the exact top 512 of that query's own scores, ties to the lower index (the [Call] of spec 1.5). A score is integer dots per head, ReLU and scale per head, then `(h0 + h1) + (h2 + h3)`, as `idx_score` (built).
- Lazy commit (rule K5) moves the commit loop; it changes no operation.
- Tested three ways: host invariance tests per stage (CI); `fpk` on the card; and `fast-invariance` at home, which replays the same tokens at windows 1, 2, 4, 8 and 16 in every slot and as trees.

**5. Fast against reference.** By snapshot replay, as the parent's 10.1 says. The reference writes snapshots and traces; the fast process loads a snapshot and follows the reference's input ids (`--amd-follow`), so a small-margin argmax cannot misalign the two traces. `tools.amd.trace compare` then applies the built tolerances: worst 0.05 and median 0.01 over the top-64 logits, same argmax where the reference margin is over 0.1. Per-layer hidden states, state differences per buffer and selection overlap are recorded. Then Gate B runs on the fast path itself.

**6. Prefill is compared with the fast path's own decode, not with the reference.** Above 64 tokens the reference prefill runs FP16 and BF16 BLAS (spec 1.5), so it differs from an int8 prefill by more than rounding. The fast prefill uses the int8 form ([Call], rule K1), so its products are bit-equal to decode. Only the GDN chunk form and chunk attention change orders. `fast-prefill` compares a 2K chunked prefill with the same tokens teacher-forced one by one.

**7. Stage plan: ten dependency levels per layer, no one-task-wide stage.** See "Not settled" for the six-stage question.

| Kind | Mirrors in the reference | Writes |
|---|---|---|
| `EMBED` | `k_embed_widen_iq` | `hyper` [T, 8192] |
| `HC_DOWN` | `k_grouped_rmsnorm_2048_iq`, the `down_inj` product, `k_hc_down_silu_q8_inj` | `down` [T, 256], `inj` [T, 4] |
| `HC_UP` | the `up` product, `k_hc_mix_finalize_q8`, `k_df_capture_tap_iq` | `mixed` [T, 2048], taps |
| `PLE` (layer 1) | `k_ple_lookup_iq`, key and value products, `k_ple_gate_streams_iq`, `k_ple_dilated_conv_add_iq`, `k_ple_prev_commit_iq` | `hyper` |
| `GDN_IN` | `gdn_qkvz` and `gdn_ba` products, `k_gdn_conv1d_silu_fast_iq` | `qkvz`, `ba` |
| `GDN_CORE` | `k_gdn_recurrence_iq`, `k_gdn_norm_gate_q8` | `core` [T, 4096]; GDN state on a writing step |
| `QSA_IN` | `attn_q`, `attn_k`, `attn_v`, `attn_idx_qk` products, `k_qsa_qkv_rope_store_kv_iq`, `k_qsa_idx_tail_commit` | `q`; KV rows; indexer keys |
| `QSA_SEL` (sparse only) | `k_qsa_idx_score_s8tc`, `k_qsa_topk_512grp_iq` (rule replaced by the exact top 512) | `sel` [T, 512] |
| `QSA_ATT` | `k_qsa_gqa8_f16tc_iq`, `k_qsa_splitkv_stage2_gate_q8` | `core` [T, 4096] |
| `BLOCK_OUT` | `gdn_out` or `attn_o` product, `k_hc_combine_cvec_norm_q8` | `hyper` |
| `MOE_GATE` | `moe_router`, `k_router_topk8_1bar_iq`, shared gate and up, `k_swiglu_512_to_q8` | `ex_id` [T, 8], `ex_w` [T, 8], `sh_act` |
| `MOE_EXP` | `k_moe_gu_silu_q8_t1`, `k_moe_down_t1`, shared down | `slot` [T, 8, 2048], `sh_out` |
| `MOE_SUM` | `k_moe_reduce8_shared_iq`, `k_hc_combine_cvec_norm_q8` | `hyper` |
| `HEAD`, `HEAD_MERGE` | `launch_output_hc_and_lmhead`, `k_lmhead_packed_argmax` | `d_out_ids`; or logit rows |
| `DF_*`, `CM_*`, `PF_*` | Tasks 64, 65, 68 to 70 | |

A layer is `HC_DOWN, HC_UP, [PLE], block-in, [QSA_SEL], core, BLOCK_OUT, HC_DOWN, HC_UP, MOE_GATE, MOE_EXP, MOE_SUM`.

**8. KV default (owner, 2026-12-15).** `kv_mode_default` becomes INT8 up to 524,288 tokens and INT4 above. Every scripted home run already passes `--kv`, so no run changes.

## Review Focus

Most likely first. Each has a pinning test in the named task.

1. A binary without the fast path is given `--amd-path fast`. The engine ignores unknown flags, so the reference would run and every fast gate would test the wrong path. Every fast subcommand runs `caps` first and needs the token `fast`; every trace record carries `"path"`; `fast-replay` refuses two traces with the same path. Tasks 62, 63.
2. A seam hole: a sampling request, `dump_logits`, a 128-token lookup burst or a direct commit above 8 reaches a reference kernel in fast mode. `matmul_iq` and every reference launch site stop the process and name the site. A temperature-0 `GEN_S` takes the fused argmax. Tasks 56, 62, 66.
3. The owner's file holds a tensor type the fast decoders do not know (the IQ3_XXS track's types are not in the repo). The loader stops before any allocation and names the tensor and type. Task 50.
4. Pending GDN rows are not applied before something reads the state: a snapshot, a trace hash, a prefix-cache save, the end of a request, a burst that accepts more than 8. Task 65 lists the flush points and tests each.
5. A window crosses position 2,051, or a query has fewer than 512 complete groups, a NaN score, or ties at the 512th score. Each token follows its own rule; the dense and sparse lists agree at the boundary. Tasks 53, 54.

Also pinned: offsets at position 1,048,575 in both KV modes (Task 53); a fast load that would pass free VRAM less 1,024 MiB refuses with its need printed (Task 62).

## File Structure

New, under `csrc/amd/fast/` unless a path is given.

| File | Responsibility | Task |
|---|---|---|
| `fp_types.hpp` | kinds, `FpW`, `FpStage`, `FpStep`, `FpCtx`, scratch layout, kind table | 47 |
| `fp_stubs.hpp` | one stub line per kind not built yet | 47 |
| `fp_launch.hpp` | the standalone launcher | 47 |
| `csrc/amd/checks_fp.hpp` | selftest check `fpk` | 47 |
| `fp_dec.hpp` | integer decode per GGML type | 48 |
| `fp_q8.hpp`, `fp_prod.hpp` | quantise, norm, tree sum; the `c8` and `w16` product bodies | 49 |
| `fp_pack.hpp` | load-time repack, type check, VRAM need | 50 |
| `fp_hc.hpp`, `fp_gdn.hpp`, `fp_qsa.hpp`, `fp_idx.hpp`, `fp_moe.hpp`, `fp_head.hpp`, `fp_ple.hpp` | decode stages | 51 to 57 |
| `fp_program.hpp` | host builder of stage lists | 58, 66 |
| `csrc/amd/checks_frames.hpp` | selftest check `frames` (C4) | 61 |
| `fast_path.hpp` | host class `FastPath`, the seam's target | 62, 66, 71 |
| `fp_draft.hpp`, `fp_commit.hpp` | drafter and selectors; commit and lazy commit | 64, 65 |
| `fp_pf_moe.hpp`, `fp_pf_gdn.hpp`, `fp_pf_qsa.hpp` | prefill stages | 68 to 70 |

Changed: `csrc/engine_iq.cu` (Tasks 62, 66, 71 only, all inside `#ifdef Q4_AMD_HIP`), `csrc/amd/snap_trace.hpp` and `csrc/amd/defaults_amd.hpp` (59), `csrc/amd/selftest_amd.cpp` (47: two stub lines and two table rows), `tools/amd/trace.py` (60), `tools/amd/run.py` and `docs/amd/HOME_RUNS.md` (63), `.github/workflows/amd.yml` (47).

## Shared interfaces (Task 47 defines them; every later task uses them)

```cpp
namespace q4amd::fp {
constexpr int FP_LDS_WORDS = 7168;                       // 28 KiB per workgroup
constexpr int FP_MAX_T = 128;
enum Kind : uint32_t { EMBED, HC_DOWN, HC_UP, PLE, GDN_IN, GDN_CORE, QSA_IN, QSA_SEL, QSA_ATT, BLOCK_OUT,
                       MOE_GATE, MOE_EXP, MOE_SUM, HEAD, HEAD_MERGE, DF_BODY, DF_HEAD, DF_SELECT, DF_CTX,
                       CM_GDN, CM_CONV, CM_KV, CM_IDX, PF_MOE, PF_GDN, PF_QSA, KIND_COUNT };
struct FpW { const uint8_t* p; uint32_t type, n, k, row_bytes; };          // one repacked tensor, rows of n by k
struct FpStage { uint32_t kind, layer, dep, n_tasks, arg[4]; };            // dep: index of the stage waited on, or TAPE_NO_DEP
struct FpStep { int T, pos0; uint8_t sparse, writes_state, head_mode, n_pending; int8_t parent[FP_MAX_T]; };
struct FpCtx { const FpModel* m; FpScratch* s; FpState* st; FpIo* io; FpStep step; };
// per kind, in its own header:
Q4AMD_FN void fp_ref_<kind>(const FpCtx*, const FpStage*);                                  // host reference, whole stage
__device__ void fp_<kind>_wg(const FpCtx*, const FpStage*, uint32_t task, uint32_t* lds);   // one workgroup's task
template <int W> __global__ void k_amd_fp_<kind>(const FpCtx*, const FpStage*);             // W = 8: c8 body; W = 16: w16 body
}
```

- `FpModel` holds every `FpW`. `FpState` holds the device pointers of the `AMD_SECS` buffers. `FpIo` holds `d_tok_ids`, the staged embedding and PLE rows, `d_out_ids`, `d_topk_v`, `d_topk_i`, `d_tree_spec`, `d_commit_path`, `d_df_top16_i`, `d_df_top16_v`. `FpScratch` holds the buffers of decision 7's "Writes" column, sized for `FP_MAX_T`, plus the pending rows of rule K5 (8 tokens by 30 layers).
- A wrapper declares `__shared__ uint32_t lds[FP_LDS_WORDS]` and calls `fp_<kind>_wg(c, st, blockIdx.x, lds)`. The tape (Wave B) calls the same `_wg` bodies.
- `fp_run_standalone(const FpCtx&, const FpStage* prog, int n, hipStream_t)` launches one kernel per stage, in order, grid `n_tasks`, block 256. It picks `W = 8` when `step.T <= 8`, else 16.
- `fp_head_mode(bool enable_sampling, bool needs_topk, bool trace)` returns `FP_HEAD_ARGMAX` or `FP_HEAD_TOP64`.

## Shared formats (additions)

- **Trace:** every record gains `"path": "ref"` or `"fast"`. With `--trace-sel`, `verify`, `nospec` and `prefill` records gain `"sel": [10 x 512 ints]`, the first token's selected groups per QSA layer, -1 where the layer ran dense. Both paths write it. As built and kept: a tree-verify record has `idx_keys_rows` set to `skipped on tree verify`; a run that never writes its requested snapshot exits 1.
- **Flags (AMD build):** `--amd-path ref|fast`; `--amd-follow <dir>` (a step's input ids come from that directory's `steps.jsonl`, not from the path's own argmax); `--amd-window <T>` (with `--amd-follow`: tokens run as verify windows of T, each followed by a commit of all T; one `tf` record per token with its top 64); `--amd-tree <spec>` (with `--amd-window`: the window uses that 8-node parent list); `--trace-sel`; `--amd-sel-from <dir>` (QSA selection is read from that trace's `sel`).
- **Fast-mode refusals:** `--trace-u`, `--trace-router`, `--trace-tree-experts`, `--dump-idx` and `--pf-elide-last` are argument errors with `--amd-path fast` until a Wave B task builds them.
- **Engine line:** `[fast] vram_need_mib=<n> stages_per_step=<n> max_launch_ms=<x>` at load and at exit.
- **`fpk` metrics:** per kind `max_ulp`, `invariant`, `max_launch_ms`, `tmac_s` for product kinds at 1, 8 and 16 columns per dense type (C33), `stage_us` (C1), `gdn_core_ms` at T = 8, 32, 64 (C14's time).

---

## Wave A

Every C++ task ends the same way; the checkboxes say what differs. "CI green" means `host-cpp`, `hip-selftest` (zero scratch, 0 errors), `hip-linux` and `python` on the task branch, and `python -m unittest tests.test_nvidia_isolation` OK locally.

### Task 47: Types, kind table, standalone launcher, check `fpk` (CI)

**Files:** Create `csrc/amd/fast/fp_types.hpp`, `fp_stubs.hpp`, `fp_launch.hpp`, `csrc/amd/checks_fp.hpp`, `tests/amd/test_fp_types.cpp`. Modify `csrc/amd/selftest_amd.cpp` (rows `fpk` and `frames` in `CHECKS[]`; the stub line for `frames`), `tests/amd/test_selftest_cli.sh` (one line per name), `.github/workflows/amd.yml` (no new job; `-Icsrc` already covers the directory).

**Interfaces:** Produces everything in "Shared interfaces". `fp_stubs.hpp` has one line per kind, `FP_STUB(<kind>)`, which defines `fp_ref_`, `fp_<kind>_wg` and the wrapper as bodies that set `io->abort`. A kernel task deletes its own line. `checks_fp.hpp` holds `static Res fpk(Ctx& x)` and a table `FpKindInfo { const char* name; uint32_t max_ulp; void (*fill)(FpCtx&, uint64_t seed); FpOut (*out)(const FpCtx&); }`, one line per kind, null `fill` for a stub.

`fpk`, for each built kind and each T in {1, 2, 4, 8, 16, 64} the kind supports: fill a one-layer synthetic model and inputs from the seed; run the stage on the card through its wrapper; run `fp_ref_<kind>` on the host; compare. Then place token 0 in every slot of every T and compare its output with the T=1 output bit for bit.

- [ ] **Step 1: Write the failing tests** in `test_fp_types.cpp`

```cpp
void test_scratch_offsets_are_64bit_and_disjoint();     // every FpScratch buffer at FP_MAX_T; no overlap; offsets are size_t
void test_kind_table_has_every_kind_once();             // KIND_COUNT rows, names unique
void test_stub_sets_abort();                            // fp_ref_ of a stubbed kind sets io->abort and writes nothing
void test_standalone_order_is_program_order();          // a host double of the launcher sees stages 0..n-1 in order
void test_width_choice();                               // T = 1..8 -> 8; T = 16, 64, 128 -> 16
```

- [ ] **Step 2: Push; CI `host-cpp` fails** (headers missing).
- [ ] **Step 3: Implement.** `fpk` prints one JSON line per kind in the built check format; a stubbed kind prints `"built": false` and does not fail the check.
- [ ] **Step 4: CI green.** `selftest_amd --list` ends with `fpk frames`.
- [ ] **Step 5: Commit** `git commit -m "Add fast-path types, standalone launcher and the fpk check"`.

### Task 48: Integer decode per type (CI)

**Files:** Create `csrc/amd/fast/fp_dec.hpp`, `tests/amd/test_fp_dec.cpp`.

**Interfaces:** Consumes `iq3_unpack`, `iq3_presigned` (built, `arith_host.hpp`). Produces `struct FpSub { int8_t q[32]; float dw, mw; uint8_t n, q_unsigned; }` and `Q4AMD_FN int fp_dec_sub(uint32_t type, const uint8_t* row, int sub, FpSub* out)` (returns 0, or -1 for an unknown type), `Q4AMD_FN bool fp_type_known(uint32_t type)`, `Q4AMD_FN bool fp_type_float(uint32_t type)`, `Q4AMD_FN int fp_sub_len(uint32_t type)`. Integer types: Q8_0, Q6_K (sub-blocks of 16), Q5_K, Q4_K (unsigned, with `mw`), IQ4_XS, IQ4_NL, Q4_0, IQ3_XXS. Float types: F32 and BF16, known but not decoded here (Task 49 gives them a plain FP32 chain). `dw` and `mw` are the type's own scale products, computed in FP32 in GGML's order. The test oracle is `gguf_trunk::dequant_block` (built) and, for IQ3_XXS, `iq3_dot_f64`.

- [ ] **Step 1: Write the failing tests**

```cpp
void test_each_type_matches_dequant_block();  // per type, 4,096 random blocks: q*dw - mw against gguf_trunk::dequant_block per weight, relative error <= 1e-5
void test_iq3_codes_equal_iq3_unpack();       // q[] and dw equal iq3_unpack's m[] and d*(2s+1)/4, bit for bit
void test_integer_ranges();                   // |q| <= 127; IQ3_XXS |q| <= 62; Q4_K, Q5_K q >= 0 and q_unsigned set
void test_unknown_type_is_refused();          // IQ2_XS, IQ3_S, IQ1_M -> -1 and fp_type_known false; F32, BF16 -> -1, known and float
```

- [ ] **Step 2: Push; `host-cpp` fails.**
- [ ] **Step 3: Implement.** GGML block layouts are in `csrc/ggml_iq_common.cuh:30-130`; read them, do not include that file (it is device-only).
- [ ] **Step 4: CI green.**
- [ ] **Step 5: Commit** `git commit -m "Add fast-path integer decode per GGML type"`.

### Task 49: Quantise, norm and the two product bodies (CI)

**Files:** Create `csrc/amd/fast/fp_q8.hpp`, `fp_prod.hpp`, `tests/amd/test_fp_prod.cpp`.

**Interfaces:** Consumes Task 48. Produces:

- `Q4AMD_FN float fp_tree_sum(const float* v, int n)` (decision 4); `Q4AMD_FN void fp_q8_quant(const float* x, int n, int8_t* q, float* scale, int* xsum)` (blocks of 32, the reference's scale rule from `k_hc_mix_finalize_q8`); `Q4AMD_FN void fp_rmsnorm_2048(const uint16_t* x_bf16, const float* w, uint16_t* y_bf16)`.
- `Q4AMD_FN float fp_row_chain(uint32_t type, const uint8_t* row, int k, const int8_t* xq, const float* xs, const int* xsum)`: the host form of decision 3 for one token and one row. `Q4AMD_FN float fp_row_float(uint32_t type, const uint8_t* row, int k, const uint16_t* x_bf16)`: F32 and BF16 tensors (the router), one `fmaf` per column in ascending order; the same body at every T.
- `template <int C> __device__ void fp_rows_c8(const FpW&, int row0, int rows, const int8_t* xq, const float* xs, const int* xsum, float* y, uint32_t* lds)`: C in 1..8, `y` is [rows][C].
- `__device__ void fp_rows_w16(const FpW&, int row0, int rows, const int* tok, int n_tok, const int8_t* xq, const float* xs, const int* xsum, float* y, uint32_t* lds)`: tiles of 16 tokens from the list, K-slices of 256 columns in LDS.
- Host models of both, `fp_model_c8` and `fp_model_w16`, which follow the device tiling with `dp4a_ss` and the built WMMA emulation.

Start from built, zero-scratch code: `k_amd_fc_sudot4` (`checks_dot2.hpp`) for `c8`; `k_amd_cgemm_i8` and `cgemm_decode.hpp` for `w16`.

- [ ] **Step 1: Write the failing tests**

```cpp
void test_chain_equals_iq3_row_int8();        // IQ3_XXS rows: fp_row_chain == iq3_row_int8, bit for bit
void test_c8_equals_chain_every_slot();       // C = 1..8, every slot, every type: bits equal fp_row_chain
void test_w16_equals_chain();                 // T = 16, 17, 64, 128, shuffled token lists: bits equal fp_row_chain
void test_c8_and_w16_agree();                 // the same token through both bodies: equal bits (rule K9)
void test_partial_tile_does_not_leak();       // T = 17: tokens 17..31 of the last tile never reach y
void test_tree_sum_is_fixed();                // n = 256, 2048, 8192: equals the written-out tree; differs from a left fold on a chosen input
void test_quant_matches_reference_rule();     // scale and int8 values for edge blocks: all zero, one huge value, NaN
void test_float_row_is_one_ascending_chain();  // F32 and BF16 rows: equals the written-out loop; equal in every slot
```

- [ ] **Step 2: Push; `host-cpp` fails.**
- [ ] **Step 3: Implement.** `fmaf` is written out; nothing relies on contraction.
- [ ] **Step 4: CI green**, zero scratch for the instantiations `fpk` uses.
- [ ] **Step 5: Commit** `git commit -m "Add fast-path quantise, norm and product bodies"`.

### Task 50: Load-time repack and the type check (CI)

**Files:** Create `csrc/amd/fast/fp_pack.hpp`, `tests/amd/test_fp_pack.cpp`.

**Interfaces:** Consumes Task 48 and `gguf_trunk.hpp`. Produces `struct FpPlan { std::vector<FpTensorPlan> t; uint64_t weight_bytes, scratch_bytes; }`, `bool fp_plan(const gguf_trunk::TrunkReader&, int max_seq, int kv_mode, FpPlan&, std::string& err)` and `void fp_repack_row(uint32_t type, const uint8_t* src, uint8_t* dst)`. Rule K3: operand order, zero extra bytes. `fp_plan` runs before any allocation.

- [ ] **Step 1: Write the failing tests**

```cpp
void test_repack_round_trips();               // per type: fp_dec_sub on the repacked row equals GGML order through the plan's permutation
void test_repack_adds_no_bytes();             // dst size == src size for every type
void test_unknown_type_names_the_tensor();    // a trunk with one IQ2_XS dense tensor: false, err has the tensor name and "IQ2_XS"; F32 and BF16 tensors are planned
void test_missing_tensor_is_named();
void test_need_counts_slots_and_pending();    // scratch_bytes includes slot [128, 8, 2048] FP32, pending rows, and no BLAS scratch
void test_mtp_layer_is_tolerated();           // a trunk with blk.40: planned as skipped, not an error
```

- [ ] **Step 2: Push; `host-cpp` fails.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: CI green.**
- [ ] **Step 5: Commit** `git commit -m "Add fast-path load plan and repack"`.

### Tasks 51 to 57: decode stages (CI; parallel, one header each)

Each task creates its header and `tests/amd/test_<header>.cpp`, deletes its lines in `fp_stubs.hpp`, and fills its `FpKindInfo` rows. Each consumes Tasks 47 and 49. Shared steps:

- [ ] **Step 1: Write the failing tests** listed in the task's row, plus `test_ref_is_batch_invariant` (token 0 in every slot of T = 2, 4, 8, 16, 64 equals T=1, bit for bit) and `test_tree_node_equals_its_chain` where the row says "tree".
- [ ] **Step 2: Push; `host-cpp` fails.**
- [ ] **Step 3: Implement** `fp_ref_<kind>`, `fp_<kind>_wg` and the wrappers, mirroring the named reference kernels (decision 2).
- [ ] **Step 4: CI green**, zero scratch for every new wrapper; the spill report's VGPR count for the `_c8` wrappers goes in the task report.
- [ ] **Step 5: Commit** `git commit -m "Add fast-path <name> stages"`.

| Task | Header | Kinds | `max_ulp` | Tests beyond the shared two |
|---|---|---|---|---|
| 51 | `fp_hc.hpp` | `EMBED`, `HC_DOWN`, `HC_UP`, `BLOCK_OUT` | 0, 4, 0, 0 | `test_embed_reads_staged_rows` (rows come from `io`, never from a device embedding table); `test_tap_layers` (taps written at layers 20, 24, 28, 32, 36 only); `test_combine_keeps_cvec_term` |
| 52 | `fp_gdn.hpp` | `GDN_IN`, `GDN_CORE` | 4, 4 | tree; `test_pending_rows_equal_eager_commit` (n_pending 0..8 applied in the state stage gives the state an eager commit gives, bit for bit); `test_verify_does_not_write_state`; `test_writing_step_writes_each_row_once` |
| 53 | `fp_qsa.hpp` | `QSA_IN`, `QSA_ATT` | 0, 4 | tree; `test_kv_rows_int8_and_int4_match_reference_layout` (512 and 256 B per token, 32 B of scales each); `test_offsets_at_position_1048575` (both modes, `size_t`); `test_dense_and_sparse_lists_agree_at_2051` (same items, same bits); `test_window_sees_earlier_window_rows` |
| 54 | `fp_idx.hpp` | `QSA_SEL` | 0 | `test_selection_equals_topk512_exact` (65,536 and 131,072 groups, 8 queries); `test_ties_nan_and_zero_scores`; `test_fewer_than_512_groups_lists_all`; `test_window_crossing_2051` (tokens below run dense, tokens above select); `test_sel_from_overrides` |
| 55 | `fp_moe.hpp` | `MOE_GATE`, `MOE_EXP`, `MOE_SUM` | 4, 4, 0 | `test_router_top8_ties_to_lower_id`; `test_slot_sum_order_is_fixed` (rule K10: a shuffled expert order gives equal bits); `test_expert_shared_by_tokens_decodes_once` (host model counts decodes); `test_mixed_expert_types` |
| 56 | `fp_head.hpp` | `HEAD`, `HEAD_MERGE` | 0, 0 | `test_argmax_ties_to_lower_id`; `test_no_logit_row_on_argmax_mode` (rule K12); `test_top64_mode_fills_sample_logits_16_rows_at_a_time`; `test_head_mode` (sampling off, or on without top-k: argmax; top-k needed or trace: top 64) |
| 57 | `fp_ple.hpp` | `PLE` | 4 | tree; `test_row_formats_iq4nl_q8_bf16`; `test_prev_commit_only_on_writing_step` |

Notes that decide something:

- **52.** `GDN_CORE` keeps the recurrence grid (32 by 16 workgroups of 8 rows). Each workgroup reads its rows once, applies pending rows, runs the window, and on a writing step writes them once.
- **54.** Scores for all T queries in one pass over the keys; selection while scoring is the builder's choice, the result is `topk512_exact`'s.
- **56.** In top-64 mode the stage writes `d_sample_logits` and the engine then runs the engine's own `k_logits_topk64_stage1` and `stage2`, unchanged, so sampling and rejection sampling keep their exact code. This is the GEN_S fix: a temperature-0 `GEN_S` request no longer pays for logits and a top 64.
- **57.** Q4_0 rows are Wave B (decision table, `check-model`).

### Task 58: Decode program builder (CI; parallel with 51 to 57)

**Files:** Create `csrc/amd/fast/fp_program.hpp`, `tests/amd/test_fp_program.cpp`.

**Interfaces:** Produces `int fp_build_forward(const FpStep&, bool run_head, FpStage* out, int cap)` for nospec steps and verify windows. Each stage's `dep` is the last stage that writes what it reads; a stage that overwrites reused scratch depends on every stage still reading the old contents (the tape's rule, `tape.hpp`).

- [ ] **Step 1: Write the failing tests**

```cpp
void test_layer_pattern();                    // QSA kinds where l % 4 == 3; PLE only at layer 1; taps flagged at 20..36
void test_stage_counts();                     // dense step: 40 * 10 + 1 (PLE) + 1 (EMBED) + head stages; sparse adds 10 QSA_SEL
void test_no_layer_stage_is_one_task_wide();  // every per-layer stage has n_tasks >= 16 at T = 1 (EMBED and HEAD_MERGE excepted)
void test_deps_cover_scratch_reuse();         // replay the program on a model of scratch: no stage reads a buffer a later-ordered writer could have overwritten
void test_dense_below_2052_sparse_above();    // step.sparse chosen per step as the engine chooses use_sparse
```

- [ ] **Step 2: Push; `host-cpp` fails.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: CI green.**
- [ ] **Step 5: Commit** `git commit -m "Add fast-path decode program builder"`.

### Task 59: Snapshot gating function and AMD defaults (CI; parallel)

**Files:** Modify `csrc/amd/snap_trace.hpp`, `csrc/amd/defaults_amd.hpp`, `tests/amd/test_snap_trace.cpp`, `tests/amd/test_defaults_amd.cpp`.

**Interfaces:** Produces `inline bool snap_due(bool armed, bool done, int cur_pos, int snap_at, bool has_dflash, bool snap_df, bool df_window, int df_ctx_len)`, the expression of `amd_after_step` (`engine_iq.cu:934`) as a function, unchanged in meaning; `kv_mode_default(max_seq)` returning 1 up to 524,288 and 2 above; `constexpr int REF_BLAS_SCRATCH_MIB = 288`, added to each `BANDS` need for the reference. Task 62 makes the engine call `snap_due`.

- [ ] **Step 1: Write the failing tests**

```cpp
void test_snap_due_waits_for_position();
void test_snap_due_waits_for_complete_drafter_window();   // df_ctx_len != cur_pos -> false; nospec (snap_df false) -> true
void test_snap_due_fires_once();
void test_kv_default_512k_int8();                         // 65,536 -> 1; 524,288 -> 1; 524,289 -> 2; 1,048,576 -> 2
void test_band_need_counts_blas_scratch();
```

- [ ] **Step 2: Push; `host-cpp` fails.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: CI green.**
- [ ] **Step 5: Commit** `git commit -m "Add snap_due and the owner's KV default"`.

### Task 60: Trace tools for the fast path (local; parallel)

**Files:** Modify `tools/amd/trace.py`, `tests/test_amd_trace.py`.

**Interfaces:** Produces `layers(ref_file, cand_file, B)` (per layer 0..40: `max_abs`, `rel_rms`, and `first_over`, the first layer whose `rel_rms` passes 1e-2), `snapdiff(a, b)` (per section: `max_rel`, `equal`), `invariance(dirs)` (per position, the `tf` rows of every directory must be equal as text), `sel_overlap(ref, cand)` (median and minimum overlap per QSA layer), and a `paths` check inside `compare` (`same_path` true fails a non-exact compare). CLI subcommands of the same names. The 1e-2 is a proposal, tightened after the first on-card run, as the parent does for its own bounds.

- [ ] **Step 1: Write the failing tests** `test_layers_names_first_bad_layer`, `test_layers_rejects_size_mismatch`, `test_snapdiff_reports_each_section`, `test_invariance_names_position_and_window`, `test_invariance_needs_equal_positions`, `test_sel_overlap_ignores_dense_layers`, `test_compare_refuses_same_path`, `test_compare_accepts_old_trace_without_path_only_with_exact`.
- [ ] **Step 2: Run** `python -m unittest tests.test_amd_trace -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the same. Expected: OK.
- [ ] **Step 5: Commit** `git commit -m "Add layer, snapshot, invariance and selection compares"`.

### Task 61: Check `frames`, frame pacing against kernel length (CI, then home; parallel)

**Files:** Create `csrc/amd/checks_frames.hpp`; delete the `frames` stub line in `selftest_amd.cpp`.

**Interfaces:** `static Res frames(Ctx& x)`. Collector C4. Kernels of 8, 16, 33, 50, 100 and 150 ms, back to back for 60 s each (10 s with `--quick`), the queue flushed between launches. Dropped and late frames come from `DwmGetCompositionTimingInfo` before and after each length. Metrics: `dropped[6]`, `late[6]`, `safe_ms` (the longest length with zero added dropped frames), `max_launch_ms`. Off Windows the frame fields are null. Run with a video playing; on a static desktop it passes by itself.

- [ ] **Step 1: Add** `frames` to the CLI test: listed, prints one JSON line, refuses without a device.
- [ ] **Step 2: Push; `hip-selftest` fails** (stub).
- [ ] **Step 3: Implement** `k_amd_frames_spin` (a bounded `wall_clock64` loop) and the check.
- [ ] **Step 4: CI green.**
- [ ] **Step 5: Commit** `git commit -m "Add the frames check"`.

### Task 62: Seam, part 1: load, forward, head (CI)

**Files:** Create `csrc/amd/fast/fast_path.hpp`. Modify `csrc/engine_iq.cu` (inside `#ifdef Q4_AMD_HIP`), `tests/amd/test_engine_flags.sh`.

**Interfaces:** Consumes Tasks 47 to 59. Produces:

```cpp
struct FastPath {
  bool load(const gguf_trunk::TrunkReader&, const FpState&, const FpIo&, int max_seq, int kv_mode, size_t free_bytes, std::string& err);
  void forward(const FpStep&, bool run_head, hipStream_t);    // builds the program, runs it standalone
  void head(int rows, int head_mode, hipStream_t);
  void flush(hipStream_t);                                    // no pending rows yet: a no-op until Task 65
  double max_launch_ms() const;
};
```

Engine edits, all guarded:

- `--amd-path`, `--amd-follow`, `--amd-window`, `--amd-tree`, `--trace-sel`, `--amd-sel-from`; `--caps` adds `fast`; the fast-mode refusals of "Shared formats".
- `init`: with `fast`, call `fp_plan` first; refuse when `weight_bytes + scratch_bytes` passes free VRAM less `VRAM_RESERVE_MIB`; skip the reference repack and scratch; call `load`.
- `forward_target_body` and `launch_output_hc_and_lmhead`: dispatch to `forward` and `head`. `matmul_iq`: with `fast`, `die("reference kernel on the fast path: " + W.name)`.
- `amd_after_step` calls `snap_due`. `amd_record` writes `path`, and `sel` under `--trace-sel`. `amd_hyper_copy` reads the fast `hyper` in fast mode, so `--trace-layers-step` works on both paths.
- Seam sites not built yet (`dflash2_draft_body`, `dflash2_commit_ctx`, `commit_verify_state_body`, `dump_logits`, `profile_step_latency`, prefill above 8 tokens) stop with `not built on the fast path: <site>`. Prefill in fast mode runs as nospec steps until Task 71.

- [ ] **Step 1: Write the failing cases** in `test_engine_flags.sh`: `--caps` has `fast`; `--amd-path bogus` exits 2; `--amd-path fast --kv bf16` exits 2; each refused flag with `fast` exits 2 and names itself; `--amd-window` without `--amd-follow` exits 2.
- [ ] **Step 2: Push; `hip-linux` fails** on the new cases.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: CI green.** The engine's spill report lists the `k_amd_fp_*` wrappers with zero scratch.
- [ ] **Step 5: Commit** `git commit -m "Add the fast-path seam for load, forward and head"`.

### Task 63: Home runs for the fast path (local, then home; parallel with 62)

**Files:** Modify `tools/amd/run.py`, `docs/amd/HOME_RUNS.md`, `tests/test_amd_run_subcommands.py`.

**Interfaces:** Consumes `_caps`, `_engine`, `_selftest`, `_checks`, `Run`, `trace` (Task 60). New subcommands in `SUBCOMMANDS`; each starts with `caps` and needs the token `fast`. `gate-a` and `gate-b` gain `--path fast`, which adds `--amd-path fast` and the same `caps` step.

| Subcommand | Steps | Pass rule |
|---|---|---|
| `fast-kernels` | `selftest --check r0,fpk,frames` | every built kind: `max_ulp` within its bound, `invariant` true, `max_launch_ms` under 250. Reports `tmac_s`, `stage_us`, `gdn_core_ms`, `safe_ms` |
| `fast-smoke` | reference: 3 prompts (short, 2K, 8K), `--mode nospec --max-new 4 --snap-save --trace --trace-layers-step 0`; fast: `--snap-load`, `--amd-follow <ref>`, same flags; `trace compare`, `trace layers` | `compare` passes; `first_over` is null on all 3; no launch over 250 ms. Reports ms per token against 5.62 |
| `fast-invariance` | fast, from one snapshot, 64 tokens followed at `--amd-window` 1, 2, 4, 8, 16 and at 3 tree specs; `trace invariance` | every position equal across all runs; the two T=1 runs equal (determinism) |
| `fast-replay` | reference traces and snapshots over the Gate A board and one snapshot each at 128K and 246K (`--quick`: 200 steps, no long snapshots); fast follows each; `compare`, `snapdiff`, `sel_overlap` | at least 2,000 steps; `compare` passes on each; overlap and state differences reported |
| `fast-prefill` | fast: a 2K and a 20K prompt prefilled by chunks, and the same tokens followed at window 1; `compare` on the first generated token, `snapdiff` | `compare` passes. Reports tok/s against 12,069 and `nongemm_ms` per 2K chunk against 25.5 |

- [ ] **Step 1: Write the failing tests** (doubles as in the file)

```python
class Fast(EngineBase):
    def test_fast_runs_fail_at_caps_on_old_engine(self):      # AMD_CAPS lacks "fast" -> failed_step "caps", no engine step
    def test_fast_smoke_passes_follow_and_snapshot(self):     # argv has --amd-path fast, --amd-follow, --snap-load
    def test_fast_smoke_fails_on_first_over(self):            # layers reports first_over 17 -> failed_step "layers", results name layer 17
    def test_fast_smoke_fails_on_same_path(self):
    def test_fast_invariance_runs_five_windows_and_trees(self):
    def test_fast_replay_needs_2000_steps(self):              # 1,500 steps -> failed
    def test_fast_replay_quick_skips_long_snapshots(self):
    def test_fast_kernels_stub_kind_is_reported_not_failed(self):
    def test_fast_kernels_fails_over_250ms(self):
    def test_fast_prefill_reports_nongemm_budget(self):       # nongemm_ms 30 -> status ok, meets_25p5 false
    def test_gate_a_path_fast_adds_flag_and_caps(self):
    def test_gate_b_path_fast_adds_flag_and_caps(self):
```

- [ ] **Step 2: Run** `python -m unittest tests.test_amd_run_subcommands -v`. Expected: FAIL, unknown subcommands.
- [ ] **Step 3: Implement**, and add `HOME_RUNS.md` steps 12 to 16 (one line each, in the order of the table, then `gate-a --path fast`).
- [ ] **Step 4: Run** `python -m unittest discover -s tests -v`. Expected: OK but the 19 known errors.
- [ ] **Step 5: Commit** `git commit -m "Add fast-path home runs"`.
- [ ] **Step 6 (home, M1):** `fast-kernels`, then `fast-smoke`.

### Task 64: Drafter and selectors (CI; parallel with 65)

**Files:** Create `csrc/amd/fast/fp_draft.hpp`, `tests/amd/test_fp_draft.cpp`; delete the `DF_*` stub lines.

**Interfaces:** Kinds `DF_BODY` (5 Q4_0 layers, block of 8), `DF_HEAD` (98,304 ids, top 16 per position into `d_df_top16_i`, `d_df_top16_v`), `DF_SELECT` (mirrors `k_df_selector_greedy_iq` and `k_df_selector_tree_iq`, including the pair term), `DF_CTX` (mirrors `dflash2_commit_ctx`). Mirrors `dflash2_draft_body` (`engine_iq.cu:3521`). The drafter's products use `fp_rows_c8<8>`.

- [ ] **Step 1: Write the failing tests** `test_top16_ties_to_lower_id`, `test_selector_tree_matches_host_rule` (verify length and `TreeSpecIQ` for chosen confidences), `test_ctx_commit_window_slides_at_2048`, `test_draft_reads_no_target_state` (the model's `FpState` target pointers are null).
- [ ] **Step 2: Push; `host-cpp` fails.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: CI green.**
- [ ] **Step 5: Commit** `git commit -m "Add fast-path drafter stages"`.

### Task 65: Commit and lazy commit (CI; parallel with 64)

**Files:** Create `csrc/amd/fast/fp_commit.hpp`, `tests/amd/test_fp_commit.cpp`; delete the `CM_*` stub lines.

**Interfaces:** Mirrors `commit_verify_state_body` (`engine_iq.cu:3965`). Kinds `CM_GDN` (flush: `GDN_CORE`'s state stage with no window), `CM_CONV` (GDN and PLE conv state), `CM_KV` (compaction along the accepted path), `CM_IDX` (indexer groups and tail). Host: `struct FpPending { int n; }`, `void fp_pending_set(FpScratch&, int n_acc, const int8_t* path)` (keeps the accepted tokens' k, v, beta and decay in the pending buffer), `bool fp_must_flush(FpFlushWhy)` with `enum FpFlushWhy { SNAPSHOT, TRACE_HASH, PREFIX_CACHE, REQUEST_END, ACCEPT_OVER_8, STATE_DUMP, PREFILL }`.

- [ ] **Step 1: Write the failing tests**

```cpp
void test_lazy_equals_eager_over_rounds();    // 50 random rounds: state after flush == eager commit each round, bit for bit
void test_every_flush_reason_flushes();       // each FpFlushWhy leaves n == 0 and the state written
void test_accept_over_8_commits_directly();   // a burst accepting 9..128 flushes first, then writes in place
void test_kv_compaction_follows_tree_path();  // rows of rejected nodes are not kept; accepted rows land at pos..pos+n
void test_pending_buffer_survives_next_projection();   // the next pass's GDN_IN overwrites qkvz; pending rows are intact
```

- [ ] **Step 2: Push; `host-cpp` fails.**
- [ ] **Step 3: Implement.** Layer 0 is not double-buffered here: the standalone launcher has no abort. The second buffer comes with the tape (Wave B, Task B1).
- [ ] **Step 4: CI green.**
- [ ] **Step 5: Commit** `git commit -m "Add fast-path commit and lazy commit"`.

### Task 66: Programs and seam, part 2: rounds (CI)

**Files:** Modify `csrc/amd/fast/fp_program.hpp`, `fast_path.hpp`, `csrc/engine_iq.cu`, `tests/amd/test_fp_program.cpp`, `tests/amd/test_engine_flags.sh`.

**Interfaces:** Produces `fp_build_draft`, `fp_build_commit(int n_acc, bool tree)`, and `FastPath::draft(int ctx_len, hipStream_t)`, `commit(int n_acc, const int8_t* path, int base_pos, hipStream_t)`, `df_commit_ctx(int n_tok, int base_pos, int skip, hipStream_t)`, a real `flush`. Engine: dispatch `dflash2_draft_body`, `dflash2_commit_ctx`, `commit_verify_state_body`, `dump_logits`, `profile_step_latency`; call `flush` at every `FpFlushWhy` site; with `--trace`, flush before each record.

- [ ] **Step 1: Write the failing tests** `test_commit_program_runs_after_verify_reads`, `test_draft_program_has_no_target_state_dep`, `test_burst_programs_use_w16` (T = 16, 32, 64, 128), `test_tree_program_carries_parents`; flag cases: `--amd-path fast --mode hybrid` and `--dump-logits` are accepted.
- [ ] **Step 2: Push; CI fails.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: CI green.**
- [ ] **Step 5: Commit** `git commit -m "Add fast-path rounds to the seam"`.

### Task 67: M2 home runs (home)

- [ ] **Step 1:** `fast-kernels` (now with the draft and commit kinds).
- [ ] **Step 2:** `fast-invariance`. Expected: every position equal.
- [ ] **Step 3:** `gate-a --path fast --quick` (short, 10K and 20K prompts). Expected: 0 mismatches for `dflash2` and `hybrid` against `nospec`.
- [ ] **Step 4:** `fast-replay --quick`. Expected: `compare` passes.
- [ ] **Step 5:** `r9 --path fast` is not added; tokens per round come from the Gate A logs. Report them beside the reference's R9 figures, and the round time against 9.20 ms. A miss is a result.

### Tasks 68 to 70: prefill stages (CI; parallel, one header each)

Same five steps as Tasks 51 to 57. Each consumes Tasks 47 and 49. Dense prefill products need no new kernel: they are `fp_rows_w16`.

| Task | Header | Kind | Mirrors | Tests beyond `test_ref_is_deterministic` |
|---|---|---|---|---|
| 68 | `fp_pf_moe.hpp` | `PF_MOE` | `k_moe_group_tokens_wl`, `k_moe_gu_silu_s8tc_pf_stile`, `k_moe_down_s8tc_pf_stile` | `test_equals_decode_moe_bit_for_bit` (the same token through `MOE_EXP` and `PF_MOE`); `test_tiles_step_16`; `test_gate_held_in_16_kib` (LDS use at most 24 KiB); `test_queue_is_longest_first_and_order_free`; `test_slot_cells_as_rule_k10` |
| 69 | `fp_pf_gdn.hpp` | `PF_GDN` | `k_pf_gdn_conv1d_silu_par_iq`, `k_pf_gdn_wy_prep_iq`, `k_pf_gdn_wy_state_and_out_iq` | `test_state_close_to_sequential` (relative difference at most 1e-4 on random chunks of 64 to 2,048; a proposal); `test_chunk_of_one_equals_decode`; `test_chunk_boundaries_do_not_change_bits` given the same chunk-64 grid |
| 70 | `fp_pf_qsa.hpp` | `PF_QSA` | `k_qsa_idx_score_s8tc_batched`, the prefill forms of `k_qsa_gqa8_f16tc_iq` | `test_causal_inside_chunk`; `test_keys_read_once_per_chunk` (host model counts key passes); `test_selection_equals_decode_selection`; `test_offsets_at_position_1048575` |

### Task 71: Seam, part 3: prefill, and M3 (CI, then home)

**Files:** Modify `csrc/amd/fast/fp_program.hpp`, `fast_path.hpp`, `csrc/engine_iq.cu`, `tests/amd/test_fp_program.cpp`.

**Interfaces:** Produces `fp_build_prefill(int B, int pos, bool is_last, bool sparse, FpStage*, int cap)` and `FastPath::prefill_chunk(int B, int pos, bool is_last, bool sparse, hipStream_t)`. The engine's chunk loop (`engine_iq.cu:3737`) dispatches to it, with its `dflash2_commit_ctx` call. One launch per stage, and the queue is flushed after each layer, so no submission can pass 250 ms. Timers around the `PF_GDN` and `PF_QSA` launches give `nongemm_ms` per chunk (C31).

- [ ] **Step 1: Write the failing tests** `test_prefill_program_has_no_head_before_last_chunk`, `test_prefill_flushes_each_layer`, `test_prefill_chunk_sizes` (256 to 8,192 as `pf_chunk_valid`), `test_prefill_sets_flush_reason`.
- [ ] **Step 2: Push; `host-cpp` fails.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: CI green.**
- [ ] **Step 5: Commit** `git commit -m "Add fast-path prefill to the seam"`.
- [ ] **Step 6 (home, M3), in order:** `fast-kernels`; `fast-prefill`; `gate-a --path fast` (full board with 128K, 246K and 500K); `fast-replay`; `gate-b --path fast`; `h2h` run 1. Expected: Gate A 0 mismatches; `compare` passes; Gate B within 2 problems of the reference per suite and at least 148/164 on the IQ3_XXS track. Speeds are reported against the floor table with their logs.

## Order and parallel work

| Group | Tasks | Shares files with |
|---|---|---|
| 1, alone | 47 | |
| 2, chain | 48, then 49 | |
| 3, side by side after 49 | 50, 51, 52, 53, 54, 55, 56, 57, 58 | only `fp_stubs.hpp` and the `FpKindInfo` table, one line each |
| 3, side by side from the start | 59, 60, 61, 63 | nothing in common |
| 4 | 62 | the only task editing `engine_iq.cu` in M1 |
| 5, side by side | 64, 65, and 68, 69, 70 | one stub line each |
| 6, chain | 66, 67, then 71 | `engine_iq.cu`, `fp_program.hpp`, `fast_path.hpp` |

Up to nine implementers in group 3 and five in group 5. Only Tasks 62, 66 and 71 touch `engine_iq.cu`, and they run one after another.

## Wave B: decision table

A row is built only when its verdict arrives. `no_data` never builds; the run is repeated. Sources: `risk` (R checks), `day-one`, `experiments`, `offline`, `tree-log`, `check-model`, and this plan's `fast-kernels`.

| # | Verdict or measurement | Keep / pass | Drop / fail |
|---|---|---|---|
| B1 | R1b (`risk`): zero aborts, resets and checksum errors, no step over 50 ms | Build the tape launcher (task below). It becomes the decode harness | The standalone launcher stays (D1(b)). HumanEval and raw are restated from R1's launch cost. B3, B4 and B17 are dropped (spec 3B) |
| B2 | `handoff`; `fresh` | `handoff` keep: rule K7's form in B1 (one acquire, then plain loads, 128-bit loads included). `fresh` keep: fresh scratch blocks as an option, judged again on round time | `handoff` drop or `no_data`: every shared load in B1 is a per-word device-scope load, as the built tape does |
| B3 | `n2` (R1m: p99 under 100 us, p99.9 under 120 us, zero stale reads, zero aborts) and R3a, after B1 | Round train with the host mailbox: draft, verify, accept and commit on one tape; `mbox_*` with `DeviceSysAtomics` on every call; one request outstanding; layer 0 double-buffered | Two syncs per round stay. A VRAM PLE row cache only on the owner's word |
| B4 | `n1_tape` (25% less wall time at 192 workgroups); `n1_touch` (1.3x); router recall at least 80% | LOAD tasks on the tape: own-tile form on `n1_tape`; touch form on `n1_touch` (not with B10); the expert predictor only with recall | Not built |
| B5 | `stage_us` from `fast-kernels` and `fast-smoke` (C1) | At most 5 us: merge stages toward six per layer, one merge per task, each judged on round time ("Not settled", item 1). Between 5 and 8: the same, and the owner sees the restated round | Above 8 us: the decode floors are restated before more decode work |
| B6 | `fewcol` (best exact primitive at 6.4 T MAC/s useful, 4 columns) | In bursts and prefill, experts with 8 or fewer tokens go to `fp_rows_c8`, the rest to `w16` (rule K9) | Bursts keep `w16` tiles for every expert; the peak floor is restated |
| B7 | `lut` (1.10x in-register decode) | A pre-signed 16 KiB LDS table variant of `fp_rows_c8` for IQ3_XXS; test: bits equal `fp_row_chain` | Not built |
| B8 | `dot2acc` and `k9_dot2`, both keep | dot2acc chains in `fp_rows_c8`, mul and add per column as Task 36 found; test: bits equal the `sudot4` body | Not built. Either one alone is a drop |
| B9 | `exact_prefill_goal`, with `nongemm_ms` from `fast-prefill` (C31, bar 25.5 ms per 2K chunk) | `stretch`: tune `w16` (rules K1 to K3), then `PF_GDN` and `PF_QSA` against 25.5 ms. `gemm_go_10` keep counts only if `nongemm_ms` is at most 17 | `short`: the prefill floor is restated to the measured rate and the owner decides. `stop`: the same, with the WMMA peak. No lossy arm is taken |
| B10 | `f16_arm` (1.10x the int8 form); `k9_f16`; `ring` | The FP16-activation prefill arm with the per-tile overflow guard, then a Gate B run that must hold 148. With `k9_f16` drop the primitive is fixed per tensor. `ring` keep: the ring variant | Not built |
| B11 | `n8` (R11c within rate, second pass under 5%), then overflow under 2% (C12) on real keys from `--dump-idx` | Threshold-carry in `QSA_SEL`: cap 4,096, overflow takes the full pass, all window tokens use the committed threshold; test: equals `topk512_exact` for any `t0` | The full exact pass stays |
| B12 | `overlap` (C30): median overlap with the reference's bin rule | 90% or more: the [Call] stands | Under 90%: the owner is told before Phase 3; the needle test and long-context Gate B decide. If they fail: the bin rule of spec 1.5 as one host function and the `QSA_SEL` epilogue |
| B13 | `pq` (10% or less at about 250K) | Certified indexer search in front of `QSA_SEL`, bounds rounded outward | Not built |
| B14 | `kvunion` (50% or less) | Union gather in `QSA_ATT`; each node keeps its own item order | Not built |
| B15 | `n5` (hashes and first-token logits equal), then C13 (prefill, decode, second prefill) | Layer-39 elision per token in `fp_build_prefill`; off for logprobs and echo | Not built |
| B16 | `union` (3% more tokens per ms on code or chat) | Union-priced term in `DF_SELECT`; drafts only | Not built |
| B17 | `anchor` (0.30 on code or 0.50 on chat at K = 4), after B1 | Draft under the verify tail | Not built |
| B18 | `shortlist` (0.65% or less); `tree-log` oracle (5% or more on code); `miss_depth_hist`; C18 (under 1% of rounds) | Shortlist head in `DF_HEAD`; a trained re-rank head (its own plan); a top-20 head; the compact 98,304-id head stays | Each not built; C18 over 1%: the full head, +0.165 GiB |
| B19 | `ntload`; `phase` | Nontemporal loads for once-per-step weight streams in `fp_prod.hpp`; expert start phases in `fp_pack.hpp` | Not built |
| B20 | `affinity`; `setprio`, then the C9 sweep (10% more T MAC/s) | Shader-array affinity for `PF_MOE`; priority ping-pong | Not built |
| B21 | `n4` (15% over IU8 on streamed data) | Nibble-split IU4 for the Q4_0 drafter and 4-bit KV attention | Not built |
| B22 | `paging`, `paging_1m`, and the VRAM the fast load prints | Both keep: all-VRAM for the 512K INT8 default and for 1M INT4 | A drop is re-read against the printed need. If it still does not fit: 1M stays opt-in and unproven, and tiered KV (technique 15) gets its own plan |
| B23 | R9 (`r9`): chat at least 2.2 and code at least 3.0 tokens per round | DFlash2 stays the drafter | Below: MTP (D10) gets its own plan in Phase 2. Chat below 1.8: MTP first, and the budget is redone |
| B24 | R3a | With B3: the embedding is read through the mapped pointer | Staged rows stay, as built |
| B25 | `check-model` PLE type; `classes` | PLE type Q4_0: Q4_0 rows in `fp_ple.hpp`. A dense type outside Task 48's set: its `fp_dec_sub` case and tests | Nothing |
| B26 | `primeq`: IU8 WMMA or `sudot4` differs from the host | | A failed check. Stop and tell the owner: decision 3 rests on it |
| B27 | `frames` `safe_ms` | Launch length for the tape and for merged prefill launches is at most `safe_ms` | Under 16 ms: one stage per launch stays in prefill |

### Task B1: Tape launcher (CI, then home). Picked by R1b pass.

**Files:** Create `csrc/amd/fast/fp_tape.hpp`, `tests/amd/test_fp_tape.cpp`. Modify `fast_path.hpp` (`--amd-harness tape|standalone`, default `tape` once this passes at home).

**Interfaces:** Consumes `tape_claim`, `tape_wait`, `tape_publish` (`tape.hpp`), the `_wg` bodies, the programs. Produces `void fp_program_to_tape(const FpStage*, int n, TapeTask*, TapeState*)` and two kernels, `k_amd_fp_tape_c8` (decode kinds) and `k_amd_fp_tape_w16` (burst kinds), each a claim loop over a switch on `kind`. Rules:

- Hand-off per B2. After `tape_wait`'s acquire, stage data is read with plain loads, 128-bit loads included (the ledger's carry). `--amd-handoff atomic` keeps per-word loads for debugging.
- Waits are bounded by `tape_wait` (20 ms of device time without progress). An aborted draft or verify is retried once. An abort in a pass that applies pending rows after layer 0, in commit, nospec or prefill fails the request (the [Call] of rule K5).
- Layer 0's lazy write goes to a second 2 MiB buffer with a pointer swap at the end of the round.
- Commit stages run beside the next draft (rule K6); only `DF_CTX` comes before the drafter's attention.
- One step per launch. Never longer than B27 allows.

- [ ] **Step 1: Write the failing tests** `test_tape_equals_standalone_on_host` (HostAtomics, 1, 2, 7 and 16 worker threads, every decode program: outputs equal the standalone order, bit for bit; under TSan), `test_abort_before_layer1_leaves_state_untouched`, `test_abort_after_layer0_reports_commit_abort`, `test_layer0_swap`, `test_program_to_tape_keeps_deps`.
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
| Elastic KV (L2), D5, a larger 3-bit share | Phases 3 and 4 of the parent |
| The reference path's collector flags on the fast path | Refused in fast mode until a Wave B row needs one |
| Making `fast` the default path | The owner's word, after M3 |

## Not settled

1. **Six stages per layer.** The spec's 825 to 910 tok/s on HumanEval assumes 240 stages per step. This plan has 400: ten dependency levels per layer, with every narrow step folded into a wide one. At 4 us per stage that is about 0.64 ms more per pass, which puts the round at about 8.5 to 9.3 ms against 9.20. Each further merge found here re-reads weights (for example GDN projections per value head read q and k twice). So the merges are B5, judged on measured stage cost, not planned blind.
2. **Dense tensor types of the IQ3_XXS track.** Not in the repo. Task 48 builds eight integer types, Task 49 adds F32 and BF16, and the fast loader refuses the rest by name (B25). The engine's own loader accepts five more (IQ3_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M).
3. **Three bounds are proposals:** per-layer `rel_rms` 1e-2 (Task 60), `max_ulp` 4 for stages that call `expf` (Tasks 51 to 57), GDN chunk state 1e-4 (Task 69). They are tightened after the first on-card run.
4. **Wave B rows other than B1** fix files, rule and numbers, not TDD steps. Those are written when the verdict arrives.
5. **The home artifact.** The owner asked to hold the collectors merge until day one. `amd/p2` is cut from `amd/p1b`, so its artifact carries both; which artifact the first home session uses is the owner's call.

## Self-review

- **Spec coverage.** Rules K1, K3, K9, K11: Tasks 48 to 50. K2, K4: Task 49's `w16`, Task 68. K5: Tasks 52, 65, B1. K6, K7: B1, B2. K8: Tasks 53, 54, 58. K10: Tasks 55, 68. K12 and the GEN_S fix: Task 56. Top-512 [Call]: Task 54, B12. Int8 prefill [Call]: decision 6, Tasks 68 to 71. Section 3B: the standalone launcher is Wave A itself. Parent seam list: Tasks 62, 66, 71. 10.1: Tasks 60, 63. KV decision: Task 59. 250 ms and frames: Tasks 61, 71, B27.
- **Ledger carries.** GEN_S: 56. Snapshot gating test: 59. 128-bit loads: B1. 288 MiB BLAS scratch: 59, 62. Trace additions: "Shared formats", 62. C30: B12. C31: 71, B9. C33 and C1: `fpk` metrics. C4: 61. C12: B11. C13: B15. C15: 53, 70. C18: B18. C9: B20. PLE Q4_0 (old Task 17): B25. R9 and MTP: B23. 64-bit offsets: 47, 53.
- **Types.** `FpStage`, `FpStep`, `FpCtx`, `fp_<kind>_wg` and `fp_ref_<kind>` are used with one spelling throughout. `FastPath` gains methods in Tasks 62, 66 and 71 and none is renamed.
