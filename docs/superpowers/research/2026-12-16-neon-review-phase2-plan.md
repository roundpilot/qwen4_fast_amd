# Neon (Gemini app) review of the Phase 2 fast-path plan, revision 1

The owner ran `.superpowers/handoff/app-review-phase2.md` in a fresh Neon chat on 2026-12-16, with the plan, techniques revision 4, the port design and `AGENTS.md` attached, and pasted the answer back. It is condensed below; every finding is kept, and none is checked against the code yet.

**Build status when it arrived:**
- **Task 47:** built. Its `fp_<kind>_wg` is already `template <int W>`, which answers critical 4.
- **Task 48:** building.

## Critical

1. **`FP_MAX_T = 128` breaks prefill.**
   - **The sizes:** Task 47 sizes `FpScratch` and `FpStep::parent` for 128 tokens, and Task 50 sizes `slot` at [128, 8, 2048] (8 MiB). But Task 71 runs chunks up to 8,192 tokens, where `slot` alone is 128–512 MiB, and `qkvz`/`hyper` add hundreds more.
   - **Fix:** separate decode and prefill scratch, or parameterise by `max_pf_chunk`, in Task 47, before later tasks lock in.
2. **Single `Kind` entries hide multi-barrier pipelines** that can't run as one stage without grid-wide barriers:
   - `DF_BODY`: 5 layers
   - `PF_MOE`: grouping plus GEMMs
   - `PF_GDN`: conv1d, WY prep and the chunk recurrence
   - `PF_QSA`: scoring, selection and attention
   - `QSA_ATT`: split-KV stages 1 and 2
   - cross-workgroup reductions in `HC_DOWN`, `HC_UP`, `PLE`, and multi-workgroup `QSA_SEL`/`MOE_EXP`

   **Fix:** split them in `enum Kind`, or in explicit sub-stage codes, in Task 47 now.
3. **No binding ABI for the parallel stage tasks.**
   - **Unset contracts:** `n_tasks` and `arg[4]` have no per-kind contract between Tasks 51–57 and Task 58. `FpModel`/`FpState`/`FpIo`/`FpScratch` lack concrete fields (40 × 256 experts, cold-expert pointers, per-layer GDN save buffers).
   - **Pointers:** unspecified whether the kernel's pointer arguments are device buffers or passed by value.
4. **`fp_<kind>_wg` not templated on W,** so c8 kernels would carry w16 WMMA code and spill. *(Already done in Task 47.)*
5. **Repack order and semantics are inverted.** Task 49 builds c8/w16 on repacked `FpW` before Task 50 defines `fp_repack_row`. Task 50's round-trip test assumes `fp_dec_sub` works the same on raw and WMMA-repacked rows, which is false for K-quants and IQ3_XXS once weights are permuted into lane order. Define the repacked layout in Task 48, or run 50 before 49.
6. **`FpStage::dep` is one `uint32_t`.** It can't express multi-predecessor joins (Task 58's scratch reuse; K6/B1's commit beside draft). Make it a small list or bitmask in Task 47.
7. **Task 52 against K5: lazy commit.**
   - **Write-back:** a verify step with `n_pending > 0` must write back the post-pending state before its speculative tokens, or pending rows overflow the 8-token buffer on round 2.
   - **Lost rows:** `qkvz`/`ba` are reused across 30 layers, so host-only `fp_pending_set` can't recover accepted rows. Task 47 needs two ping-pong 3 MiB per-layer (k, v, beta, decay) buffers.
8. **Two Gate A breaks in sparse attention.**
   - **(a) The dense/sparse switch:** `FpStep::sparse` is one scalar per step, so a window crossing position 2,051 runs its later tokens dense.
   - **(b) Group competition:** the plan never says how 4-token groups completed inside a verify, burst or tree window enter the top-512. If nospec makes them compete while verify attends to them unconditionally, Gate A breaks at every 4-token boundary past 2,051.
9. **`PF_MOE` can't pass both of its tests.** Bit-equal to decode MoE needs FP32 gate (32 KiB > the 28 KiB LDS limit); 16 KiB means FP16, which rounds.
   - **Fix:** compute gate and up together per 32-channel Q8_1 block, and keep only the quantised 16 × 512 int8 plus scales (8 KiB) in LDS.
10. **VRAM at both profiles.**
    - **(a)** Task 59 forces INT8 KV up to 524,288 regardless of weight size: about 25.9 GiB on the 4-bit UD-IQ4_XS file, which runs out of memory, and nearly no headroom on IQ3_XXS with the display or MTP.
    - **(b)** Task 62 checks only weights plus scratch against free minus 1 GiB, leaving out 5.47–5.95 GiB of KV, indexer and state plus prefill scratch. It uses HIP's free memory, not WDDM's DXGI budget.
11. **The stage-count risk is understated.** Decision 7 already emits 404–414 stages per step before splitting the barriers above, so the real count is about 450–600+. That matches the unfused 480-stage case that technique 1 puts at 690–750 tok/s, below the floor.
    - **Rounds:** a round pays this across draft, verify and commit.
    - **Standalone:** under D1(b), 450+ Windows launches per step is far worse than 3B's 100–200.
    - **Better plan:** audit the real barriers now, and take fusions that don't re-read weights in Wave A. Notably, fuse `MOE_DOWN` + `MOE_SUM` + `hc_combine` by output-column tiles. That removes 40 stages and the whole slot buffer, keeping slot order 0..7.

## Important

- **Tasks 48, 49 and B1: the runtime type switch.** `switch (W.type)` over 8 formats inside c8/w16, and later every body inside one tape kernel, risks spills. Specialise wrappers per type on the host in Wave A, and budget the tape kernel's VGPRs early.
- **Task 48 and decision 3: two decode bugs.**
  - **Sign:** Task 48 tests `q*dw - mw`, but decision 3 adds `fmaf(xsum, mw*xs, acc)` for Q4_K/Q5_K. Say whether `mw` is stored negated.
  - **Range:** `|q| ≤ 127` fails valid Q8_0 weights of −128.
- **Tasks 47, 53 and 65: trees need a depth per node.** `FpStep` has no `depth[]` or `pos[]`. Task 53 must separate the logical position (pos0 + depth, for RoPE, the mask and the group index) from the speculative KV slot (pos0 + i, so siblings don't collide), and reserve FP_MAX_T speculative slots past `max_seq`.
- **Tasks 49 and 53: batch invariance.** Forbid T-dependent split-K and T-dependent split-KV boundaries (online softmax across splits). Specify `fp_tree_sum` zero-padding for n < 2048.
- **Tasks 54 and 70: QSA_SEL storage.** T=8 top-512 candidates need 32 KiB (> 28 KiB of LDS), and there's no score scratch (64 MiB at T=128 and 512K; GiBs at B=8,192). Specify query tiling.
- **Tasks 61, 62 and 71: Windows launch gaps.**
  - `PF_QSA` at B=8,192 and 512K–1M is 0.55–1.1 T MAC in one launch, risking a TDR.
  - "Flush the queue after each layer" names no HIP call.
  - `max_launch_ms()` names no low-overhead timer.
- **Tasks 60 and 63: the `same_path` guard** fails `fast-prefill`'s fast-against-fast compare. Add `--allow-same-path`.
- **Tasks 54, 60 and 63: arithmetic replays need `--amd-sel-from <ref>`,** or the top-512 rule difference false-fails them. Measure `sel_overlap` separately.
- **Tasks 56, 62 and 63: argmax never checked.** `--trace` forces top-64, so `FP_HEAD_ARGMAX` is never tested. Assert argmax equals argmax(top-64), and specify head chunking for T > 16.
- **Tasks 63, 64 and 67: no drafter compare.** The fast drafter is never compared with the reference. Add a snapshot replay of `d_df_top16_i/v` and `TreeSpecIQ`.
- **Tasks 60 and 63: state blind spots.**
  - `fast-smoke` checks only step 0.
  - `snapdiff` has no threshold.
  - `fast-prefill` checks only the first token and doesn't log Q8_1 against FP16/BF16 drift.
- **Tasks 51–57 and 63: `fpk` bounds.** `max_ulp = 0` on rsqrtf/Q8 stages and 4 on expf stages will false-fail when a 1-ULP difference flips an int8 by ±1. Separate float-ULP and int8 ±1 tolerances, or use correctly rounded `1.0f/sqrtf`.
- **Tasks 48, 57, 64, B23 and B25: Wave A independence.**
  - **PLE:** Q4_0 PLE deferred to B25, though Task 48 has Q4_0.
  - **Types:** five GGML types the engine accepts are missing (IQ3_S, IQ2_*, IQ1_M), which could stop M1 loading.
  - **Drafter:** Task 64 builds DFlash2 before R9 decides DFlash2 against MTP.
  - **Dead code:** if R1b fails, `dep` and Task 58's dependency tracking go unused.
- **Parallel conflicts.**
  - Tasks 51–57, 64, 65 and 68–70 also touch `checks_fp.hpp` and `fp_launch.hpp`, missing from their file lists.
  - Task 63 needs Task 60's `trace.py` subcommands.
  - Task 61 depends on Task 47.

## Minor

- **Partial tiles:** Task 49 should test T = 9 and 15.
- **1M offsets:** Task 65's `CM_KV`/`CM_IDX` need a test at position 1,048,575.
- **`fp_rows_c8<C>`:** say whether C is dispatched per width or padded.
- **Line drift:** `engine_iq.cu` line numbers move after Task 62; anchor edits by function name.
- **Teacher-forced prefill check:** 20K at window 1 might take 3–5 minutes; offer `--quick` or document the time.
- **Collector fixes:** fixes made on `amd/p1b` after day one need a rebase into `amd/p2` before M1.

## Neon couldn't check

- the seam's completeness, and whether the engine picks sparse per token or per step
- the built helpers' signatures and scratch
- the reference kernels' internal reductions
- whether CI compiles `csrc/amd/fast/` into both binaries and enforces zero scratch on `k_amd_fp_*` in both
