# Neon (Gemini app) review of the Phase 1b collectors plan, revision 2

The owner ran `app-review-prompts.md` review 2 in a fresh Neon chat on 2026-12-15 and pasted the answer back. The techniques document and `AGENTS.md` were not attached (the Phase 0–1 plan was attached instead), so Neon's spec-coverage section is partial. Condensed; every finding is kept. None is checked against the code yet.

## 1. Spec coverage

- **[Important] Unassigned collectors:** C2, C3, C5, C6, C7, C12, C20 and C26–C29 appear in no task and not in "Left for Phase 2". C11 is only partly assigned.
- **[Important] T31's `meets_touch_1p3x`** is read by neither `experiments` (T33) nor `day-one` (T45).
- **[Minor] `day-one` (T45) misses three probes:** it doesn't promote T42's `has_setprio`, or check T36's `nt_policy` and `vopd_cgemm`.

## 2. gfx1100 and Windows design

- **[Critical] T36, T42: builtin checks break under HIP's two passes.** `#if __has_builtin(__builtin_amdgcn_*)` is 0 in the host pass, so stubs vanish or availability always reports false. Declare kernels unconditionally, and report availability from inside `#ifdef __HIP_DEVICE_COMPILE__` through a device output word.
- **[Critical] T39 `handoff`: writers can lap readers.**
  - **Modes 0 and 1** reuse one 4 KiB block per pair with no reader acknowledgment. Writers overwrite round r+1 while readers still read round r, which guarantees torn reads and a false fail.
  - **Mode 2** needs `ring_size ≥ rounds_per_launch`, or an ack.
- **[Critical] T31, T39: grids sized without an occupancy query.**
  - **The grid:** `x.cus * 4` workgroups are hard-coded. `multiProcessorCount` may be 48 (WGPs) or 96 (CUs), and 384 workgroups at 28 KiB of LDS can't all be resident, which risks deadlock or TDR. Use `hipOccupancyMaxActiveBlocksPerMultiprocessor`.
  - **No escape:** `k_amd_touch_read`'s traffic workgroups have no device-time abort.
- **[Critical] T42 `iu4_probe` is wrong.**
  - **Width:** lane 0's two words hold 16 nibbles, not 64.
  - **Collision:** B nibble j = min(j+1, 15) collides at j = 14 and 15.
  - **The method can't work:** if A and B share the same K permutation, A[p]·B[j] gives p whatever the permutation is.
- **[Critical] T36 `nt_policy`:** `th:TH_LOAD_NT` is gfx1200 syntax. gfx1100 prints `glc`/`slc`/`dlc` on vector loads. And the "first load" of `k_amd_nt_stream` is usually a scalar kernarg load, so it would misreport `none`.
- **[Important] T32, T40: Windows APIs and linking.** `SetThreadPriority` and `GetProcessMemoryInfo` need `_WIN32` guards and possibly `psapi.lib`. `IDXGIAdapter3::QueryVideoMemoryInfo` needs `dxgi.lib` or a dynamic load. Neither task updates `amd.yml` or `build_home.ps1`.
- **[Important] T40:** match the DXGI adapter by `AdapterLuid` (`hipDeviceProp_t::luid`) or PCI id, not by name.
- **[Important] T32: two gaps.**
  - **Cost:** scalar `mbox_bad` makes 2,312 serial system-scope PCIe loads per launch (1–2 ms).
  - **Lifecycle:** no clean shutdown flag for the host thread, and no sequence resynchronisation after an abort and retry.
- **[Important] T38 `coissue`:**
  - **Uneven split:** 6 WMMA waves plus 2 VALU waves per 8-wave workgroup leaves two SIMDs without VALU waves.
  - **No launch-time bound** is specified.
- **[Minor] T32:** the stage-15 store kind for the 2,304-word copy and the atomic for `copy_bad` are unspecified.

## 3. Implementer unambiguity

- **[Critical] T37 `cgemm`: the slab and the reduction.**
  - **The slab:** N = K = 2,048 at 256 tokens is about 1.6 MiB, against "a 256 MiB slab". The mapping (batched matrices or larger N) is undefined.
  - **The reduction:** the K = 2,048 reduction order (`fmaf` or `+`, block order) needed for bit equality with `iq3_dot_folded` is undefined.
- **[Critical] T44 `union_sim`: units and unseen tokens.** `added` and `U` don't say per-layer mean or 40-layer sum, a 40x difference. Pricing tokens unseen in the fit fold is undefined.
- **[Critical] T44 `pq_fraction`:** "the reference's bin rule" is defined in neither plan, since C30 was deferred. Combining the two 262,144 dumps (QSA layers 0 and 9) is unspecified.
- **[Important] T31 part 1 is underspecified:**
  - threads per workgroup
  - whether readers partition or each reads the whole buffer
  - `ready` as a counter or a flag
  - when traffic workgroups start
  - `gbps_*` aggregation
  - the `placement` schema
- **[Important] T31 part 2 is underspecified:**
  - whether mode 1 copies its tile before or after `tape_wait`
  - threads per workgroup, and `narrow_iters` calibration
  - no sink, so `-O3` can delete mode 2's loads
- **[Important] T38 is underspecified:**
  - "same length" is undefined
  - `iters` is missing
  - the VALU loop needs independent accumulators to dual-issue
  - `tmacs_*` normalisation is undefined
- **[Important] T39 is underspecified:** threads, ring size, rounds per launch, the ring's VRAM check, and whether `gbps_plain` comes from mode 1 or 2.
- **[Important] T43 `--dump-idx` is ambiguous in four places:**
  - "QSA layers 0 and 9" should name QSA indices.
  - Prefill chunks give 2,048–4,096 queries (0.5–2 GiB, too big for Python), and nospec never decodes at 65,536 for a 270K prompt.
  - `<pos>` doesn't say threshold or actual position.
  - `--trace-tree-experts` must transpose T28's layer-major slots to the node-major `(i*40+L)*8+j` layout.
- **[Important] T36 `dot2` is underspecified:**
  - **Inputs:** K, N, activation and scale generation, and the non-integer FP16 inputs for `round_model`.
  - **The bar:** `beats_iu8_c4`, > or ≥.
  - **Exactness:** the `fmaf` sub-block order for bit equality.
  - **Pairing count:** `probe_report.py` must count only `v_dual_dot2acc :: v_dual_dot2acc`, per C instantiation.
- **[Important] T41:** the exact byte count of "1.183 MB" and the span stride padding are missing, as are threads and load width; the `state_ratio` formula is missing.
- **[Important] T42 `hwid`:** the `simm16` for `HW_REG_HW_ID1` and the bit masks are missing.
- **[Important] T44 analysers: four gaps.**
  - `anchor_hits` lacks the 0.30/0.50 threshold choice and the path-probability `temp`/`decay`.
  - `shortlist_coverage` lacks folds, and can't align `tree.jsonl` with `steps.jsonl`.
  - `iq3_entropy` doesn't say how it gets the grid.
  - 256 MiB per tensor in stdlib Python is too slow without a global cap.
- **[Minor] T35:** `dot2acc_split`'s order is unspecified, and testing every finite FP16 d overflows to inf. **T37:** no denominator floor for relative error.
- **[Minor] T30a:** `ms_iu8 ≥ 1.15 × ms_nib` is a 13% time cut, not 15%. **T34:** behaviour with both `--table` and `--table-mib` is unspecified.

## 4. Cross-task agreement and order

- **[Critical] T34 and T31/T32/T36–42: stub tests against r0's refusal.** Every task's step-1 test expects `not built` from a stub with no GPU, but a failed r0 refuses every later check. Dispatch precedence must be `needs_flag` → `is_stub` → `has_device`. *(Sent to the Task 34 implementer as an addendum.)*
- **[Critical] T45: `gemm_credible` is dead logic.** `gemm_go` (≥ 75 TFLOPS) implies `gemm_credible` (≥ 68), so 68–75 still gives `restate`.
- **[Important] T32:** r1m's `pass` inherits R1b's "max step ≤ 50 ms", which breaks the correctness-only rule. Drop it.
- **[Important] T31's `placement` depends on T42's `hwid`,** yet they run in parallel. Probe the builtin in `checks_r12.hpp`, or order T31 after T42.
- **[Important] T44 against Known Limits:** `shortlist_coverage`'s `no_data` rule doesn't match the limits text (first node only, against none).
- **[Important] T45 `offline`:** chat reuses `--mode both`, mixing nospec steps with dflash2 trees. Use `--mode dflash2`, and state `--max-seq` and `--max-new`.
- **[Important] T36 and T45: the probes file on Windows.** Copying the Linux `probes.json` to `hip-windows` needs `needs: hip-selftest` and an artifact step, and `build_home.ps1` doesn't make `probes.json`.
- **[Minor] Cross-plan mismatches:**
  - "Where each step is verified" still says push to `amd/7900xtx-design`.
  - T45 doesn't say whether `day-one` skips `paging` when r0 fails, or how a missing `probes.json` counts.
  - T31, T37 and T40 put the 250 ms bound inside `pass`: an unstated exception to the rule.

## 5. False keeps and false kills

- **[Critical] T32 r1m:**
  - **False kill:** uniform random gathers over the unpinned 10.73 GiB file mean about 72% of launches hit a cold page, even with 99% of pages warm.
  - **False keep:** posting at stage 0 and timing only at stage 15 hides the length of stages 0–14 and the PCIe read of the reply.
- **[Critical] T40 paging:**
  - **False kill:** a 64 MiB timing (about 80 µs) against a 90% cutoff trips on DWM jitter.
  - **False keep:** touching only slab 0 and slab k keeps them most recently used, so WDDM evicts the middle slabs first; and the repeat runs of 64 MiB hit the Infinity Cache.
- **[Critical] T38 coissue, false kill:** equal iteration counts let VALU waves finish 30–60x earlier and exit.
- **[Critical] T39 and T45 handoff, false keep:** `keep` doesn't require `stale_inplace_plain > 0`, so a blind test (pairs on one WGP) still keeps.
- **[Important] T31 r12 part 2:** mode 2 pays mode 1's LDS copy, or loses its loads to `-O3`, which lowers `saving_pct_touch`.
- **[Important] T36 and T45 dot2: both ways.**
  - **False kill:** `dot2` drops on Linux `dual_dot2acc == 0` even if Windows pairs.
  - **False keep:** summing across instantiations, or counting `dot2acc :: mov` pairs.
- **[Important] T41 phase, false keep:** `spread_pct = best/worst − 1` is symmetric, so spreading that hurts by 5% still keeps.
- **[Important] T44, both ways:**
  - **Shortlist:** coverage omits the bonus token (false keep); one top-64 row per step instead of n (false kill).
  - **Union simulation:** a context-free expert table overstates reuse (false keep).
- **[Important] T44 pq_fraction:** round up `norm(q_m)` and the scale product too, or `sqrt` rounding trips `bound ≥ score`.
- **[Important] T29 and T33 N5:**
  - **Mode:** running only in nospec could miss drafter state that only dflash2 or hybrid capture from layer 39. *(The T29 report found no layer-39 drafter reader.)*
  - **Snapshot position:** `--snap-at 1` against the full prompt. *(Already fixed in 2c951d1.)*
- **[Minor] T45:** `offline idx` at `--max-seq 300000` on the 4-bit trunk exceeds the 256K budget, risking OOM.

## 6. Claims Neon couldn't check

Without the code, Neon couldn't confirm:
- the engine line references, and `kernels_iq_sm86.cuh:4273`
- the IQ3 scale formula
- whether the indexer materialises the score matrix
- whether verify emits n top-64 rows
- whether dflash2 prefill reads layer 39
- the `tape.hpp` commits on `amd/p1b`
- r5's field names
- `_target` reading `metrics`
- whether the build flags match
- whether the 4-bit trunk has IQ3_XXS tensors (for `iq3_entropy`)
