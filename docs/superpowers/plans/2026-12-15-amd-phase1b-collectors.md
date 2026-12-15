# qwen4_fast on RX 7900 XTX: Phase 1b Data Collectors Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the collectors and analysers that let one more home session on the RX 7900 XTX decide which new techniques go into the Phase 2 plan, and whether exact prefill at the 4090 floor stays a goal.

**Revision 3 of this plan, 2026-12-15.** It follows revision 4 of the techniques document and answers Neon's review of plan revision 2 (`docs/superpowers/research/2026-12-15-neon-review-plan1b-r2.md`). Every finding was checked against the code; "Review dispositions" at the end lists what was rejected.

| Tasks | State |
|---|---|
| 24 to 30, 33 | Built. Green together on branch `amd/p1b` (CI run 49579786112). Text unchanged, as built |
| 34, 35, 43, 44 | Built from revision 2, each on its own branch (`amd/p1b-t34`, `-t35`, `-t43`, `-t44`). Text unchanged, as built. Task 34 also carries the dispatch addendum: `needs_flag`, then a stub prints `not built` with no device, then a failed or missing R0 refuses |
| 30a, 34a, 35a, 44a | **Fix tasks on built code.** 30a was held; 34a, 35a and 44a are new in this revision |
| 31, 32, 36, 37, 39 to 42 | Held until now. Rewritten below; build from this text only |
| 38 | Dropped. VALU beside WMMA cannot pass the WMMA peak (spec, C24) |
| 46 | New: check `primeq`, primitive bit-equality on the card |
| 45 | Held. Rewritten; last |

The ledger is `.superpowers/sdd/2026-12-15-amd-phase1b-collectors/progress.md`. Its rulings hold here: the device-time wait rule (commit `32c69e1`), `req_seq` published by a release store (fix `21e2ef1`), no timing from a `--trace-router` run, the N5 snapshot at the full prompt length.

**Architecture:** Addendum to the Phase 0-1 plan; tasks continue at 24. Three kinds of collector: engine log flags inside `#ifdef Q4_AMD_HIP`, model-free checks added to `selftest_amd`, and stdlib Python analysers. Four `tools/amd/run.py` subcommands (`tree-log`, `experiments`, `day-one`, `offline`) run them, one command and one directory each. From Task 34 on, each new selftest check lives in its own header, so the checks can be built side by side. No fast-path kernel is built here.

**Tech Stack:** C++17, HIP (ROCm 7.x, gfx1100), Python 3.13 stdlib, GitHub Actions (`amd.yml`).

**Spec:** `docs/superpowers/specs/2026-12-15-amd-novel-techniques.md`, revision 4 (section 7 lists the collectors C1 to C33; section 1.5 has the top-512 rule and its [Call]; section 3 gives each technique's home check; section 3A the design rules K1 to K12; section 6 the day-one tests). Parent: `docs/superpowers/specs/2026-12-14-amd-7900xtx-port-design.md` (Goal 0 is the RTX 4090 floor). LiteTree: `docs/superpowers/research/2026-12-15-solospec-notes.md`. Formats and tools: `docs/superpowers/plans/2026-12-14-amd-7900xtx-phase0-1.md`, section "Shared formats". Repo rules: `AGENTS.md` section 7.

## Where each step is verified

- **local**: this laptop. `python -m unittest tests.<module> -v`. It can compile host C++ but cannot run the built program, so C++ is never verified here.
- **CI**: `.github/workflows/amd.yml`, which runs on every `amd/**` branch of `origin`. Each task pushes its own branch (`amd/p1b-t<N>`); the integration branch is `amd/p1b`. `host-cpp` builds and runs every `tests/amd/test_*.cpp` on g++ and cl (new files are picked up by the glob); `hip-selftest` builds `selftest_amd` and enforces zero scratch; `hip-linux` builds the engine and runs `tests/amd/test_engine_flags.sh`.
- **home**: the owner runs one command and sends the directory back.

The design documents live on `amd/7900xtx-design`; no code is pushed there. Never push to `main`.

## Two findings that change the brief

1. **The drafter emits 16 candidates per position, not 20** (`d_df_top16_i`, `d_df_top16_v`, 7 x 16, `csrc/engine_iq.cu:2370`). The collector logs those 16. A top-20 needs a new head kernel, which is not a collector. The analyser reports how often the target's token is outside the 16, so Phase 2 knows whether 20 would matter.
2. **The DFlash2 tree selector is already parent-aware.** `k_df_selector_tree_iq` (`csrc/kernels_iq_sm86.cuh:4273`) adds a learned pair term (`pred_cb[parent] * h_proj[depth] . succ_cb[candidate]`) to each candidate's logit. The logged baseline therefore includes it. The oracle measures the headroom left above it; the analyser also simulates a tree from the logits alone, so the pair term's own share is visible.

## Global Constraints

Every task's requirements include these. Values are copied from the specs.

- Every edit to an existing `csrc/` file is inside `#ifdef Q4_AMD_HIP`; `python -m unittest tests.test_nvidia_isolation` stays OK and its baseline is not regenerated. `csrc/engine.cu`, `csrc/metal/`, `.github/workflows/ci.yml` and `.github/workflows/build-release.yml` are never edited.
- New AMD kernels are named `k_amd_*` and show zero scratch in the spill report. "No kernel may run longer than 250 ms." No registry or driver setting is changed.
- Rule 5 of 6.2: "Kernel arithmetic lives in plain inline functions that also compile as host C++." Each new check compares its device result with such a function.
- Device code is built with the flag set of `AGENTS.md` build command 6 and section 7, unchanged: `-x hip -std=c++17 -O3 -fno-fast-math -ffp-contract=off -fhip-fp32-correctly-rounded-divide-sqrt -DQ4_AMD_HIP --offload-arch=gfx1100 -Icsrc -Werror=ignored-attributes`. No task adds, drops or relaxes a flag; a `__shared__` array is never declared after a union body.
- Collectors change no output: a run with a new log flag produces the same token ids as a run without it.
- Home runs are greedy (temperature 0), one command, one directory under `benchmarks/a2a_rx7900xtx_heretic_v3/`, and every number in `results` names its source log.
- Kill rules, copied: LiteTree "drop the idea if the oracle gain is under 5% accepted length on code prompts"; N1 expert part "Kill ... below 80%" recall; R12 "at least 25% less wall time, identical checksums"; N2 "zero stale or torn reads (checksums), p99 wait under 100 us, zero aborts", and p99.9 under 120 us (Neon); N4 "bit-equal to a scalar result", and at least 15% faster than IU8 on streamed data (revision 3; the 1.6x of Task 30 is a register-rate figure and is recorded, not judged); N8 "selections identical to the scalar rule; second-pass rate under 5%"; N5 "Snapshot hashes ... must be equal; first-token logits equal"; grid "every `iq3xxs_grid` byte is in {4, 12, ..., 52, 62}".
- A missed speed or rate target is a result, not a failed run. A check fails only on a wrong value, an abort, a reset or a missing measurement. So every check's `pass` is correctness only; each target is a boolean inside the check's `metrics` object (`meets_15pct`, `within_rate`, `meets_25pct`, `meets_100us`, and the `meets_*` of Tasks 36 to 42), and `run.py` turns that metric into a `keep` or `drop` verdict with status `ok`. Task 33's `_target` reads `metrics` and nothing else. A measurement that is missing gives the verdict `no_data`, never `keep` or `drop`.
- The engine ignores flags it does not know (the argument loop at `csrc/engine_iq.cu:4566-4682` has no final `else`). Every home run therefore starts with the `caps` step of Task 33, and no task relies on an old binary failing by itself.
- No number from CI is a performance result. Only saved home logs are quoted.
- The owner's non-negotiables hold in every task: the RTX 4090 floor is the target; Gate A is token-exact; Gate B guards quality; gfx1100 only; no hand-written assembly (compiler builtins are fine, and a builtin that does not exist ends that idea); no driver or registry change; no kernel over 250 ms.
- A check never allocates past free VRAM minus 1,024 MiB. One check is the stated exception: `paging` (Task 40), which exists to find where that line is. It runs only with `--allow-overcommit`, last, and stops one step past the threshold.
- Kill and keep numbers of the revision 3 checks are in the table of Task 45 and are copied from section 7 of the spec.
- **Grids.** No grid is sized from `multiProcessorCount` alone; it may be 48 or 96. Every new kernel's grid is `occ * x.cus` workgroups, with `occ` from `hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ, <that kernel>, <its block size>, 0)`, as R1b does (`csrc/amd/selftest_amd.cpp:1511-1513`). Task 34a adds the helper `occ_grid`. A check prints `occ` and `workgroups` in `metrics`. Block size is 256 threads unless a task says otherwise.
- **Builtin probes.** `__has_builtin` may be 0 in HIP's host pass. So a kernel, its launch and its metrics are never behind `__has_builtin` at file scope. The kernel is declared always. Inside its body: `#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(<builtin>)` uses the builtin and stores 1 to an output word; `#else` stores 0. The host reads that word and prints `has_<name>`. A missing builtin gives `pass: true` and a `drop` verdict.
- **`pass` and the 250 ms rule.** `pass` is correctness only, with one stated exception: a launch over 250 ms fails the check, because that limit is an owner's rule, not a target. No other time or rate is in a pass expression.
- **Exactness that is itself the question** (does FP16 WMMA or dot2acc give exact integer sums) is a boolean in `metrics`, not part of `pass`. `pass` then holds those outputs to a loose bound only, so a hardware fact cannot fail the run.
- **Every wait in a kernel is bounded** by device time (`tape_wait`'s rule, 20 ms without progress, then abort). A loop that runs "while others work" also ends at an abort flag and after 100 ms of its own device time.
- **Sustained rates.** A rate that a target reads is taken from launches run back to back for 3 s, each sized to at most 100 ms: the median of the launches that end in the last second. A short burst can run at a clock the card does not hold.
- Python is stdlib only. Code comments are one line. Commit messages are plain, with no attribution lines.
- Network: scripts contact `127.0.0.1` only. Never contact 172.27.48.154. No ping or scan.

## Review Focus

Most likely first. Each has a pinning test in the named task.

1. The Windows artifact at home predates this addendum (no `--trace-tree`, no `r12`). An old engine ignores the new flags and an old selftest exits 2 on a new check name, so both subcommands first run the `caps` step: `failed_step` is `caps`, the error names the binary and what it lacks, and nothing long has started. It never reports a verdict. Tasks 27 to 29 (the line), Task 33 (the check).
2. `tree.jsonl` comes from a run that died or does not replay (truncated last line, `accepted` that the logged tree cannot produce): the analyser stops with the prompt and line named. Task 24.
3. Too few rounds to judge (a `--quick` run, short outputs): the verdict is `no_data`, never `keep` or `drop`. Task 24.
4. One experiment's step crashes inside `experiments`: the other experiments still run, `summary.json` lists the error per experiment and names the first failed step. Task 33.
5. No device, or a check cannot get its memory: the new selftest checks print one refused or failed JSON line each and never allocate past free minus 1,024 MiB (`paging` excepted, by flag). Tasks 30 to 42.
6. A target is read from the wrong place, or `pass` carries a speed term: `meets_*` are inside `metrics`; no pass expression has a rate, a time or a `meets_*` in it. Tasks 30a to 42; the doubles of Task 45 pin it.
7. A builtin is missing in the HIP SDK's clang, or `__has_builtin` is 0 in the host pass: the check still builds, the device word says which, `has_<name>: false` comes with `pass: true`, and the verdict is `drop`. No assembly fallback. Tasks 36, 41, 42, 46.
8. The `paging` sweep makes the desktop slow or runs a kernel long: each launch reads one 256 MiB slab (under 250 ms even at 1.1 GB/s), the sweep stops one step past the threshold, and frees everything. Task 40.
9. A stub left unfilled reaches home: a stub prints `pass: false` with `not built`, so its verdict is `no_data`, never `keep`. Task 34.
10. A false keep or false kill from the test itself: a blind stale-read test, a writer lapping a reader, a cached "uncached" read, a symmetric spread, a burst clock, a pattern-filled slab. Each has a named guard in its task (39, 40, 41, 36, 37).

## File Structure

| File | Change |
|---|---|
| `tools/amd/tree_oracle.py` | new: tree log reader, replay, oracle, simulated trees, verdict |
| `tools/amd/trace.py` | `round_stats` gains router recall |
| `tools/amd/run.py` | subcommands `tree-log`, `experiments` |
| `docs/amd/HOME_RUNS.md` | steps 8 and 9 |
| `csrc/amd/arith_host.hpp` | `q4_dot_ref`, `q4_dot_nib`, `topk512_carry` |
| `csrc/amd/tape.hpp` | `load_claim`, mailbox functions, R12 work functions |
| `csrc/amd/snap_trace.hpp` | `TraceWriter::open` file name, `num`, `tree_parents` |
| `csrc/amd/selftest_amd.cpp` | checks `r5n`, `r11c` (`r12` and `r1m` moved to their own headers, below) |
| `csrc/engine_iq.cu` | `--caps`, `--trace-tree`, `--trace-router`, `--pf-elide-last`, head rows on the last prefill record (AMD build only) |
| `tests/amd/test_iq3xxs_grid.cpp` | new host test |
| `.github/workflows/amd.yml` | one cross-check line in `host-cpp` |

Added by this revision:

| File | Change | Task |
|---|---|---|
| `csrc/amd/selftest_amd.cpp` | table-driven check list (34, built); `primeq` in place of `coissue`, `--hold-mib`, `occ_grid` (34a); `meets_15pct` in `r5n`, the sustained rate and `meets_93tflops` in `r5` (30a) | 34, 34a, 30a |
| `csrc/amd/checks_r12.hpp`, `checks_r1m.hpp` | checks `r12`, `r1m` | 31, 32 |
| `csrc/amd/checks_dot2.hpp`, `checks_cgemm.hpp`, `checks_handoff.hpp`, `checks_stream.hpp`, `checks_probe.hpp`, `checks_paging.hpp` | checks `dot2`, `cgemm`, `handoff`, `ntload` and `phase`, `iu4ord` and `hwid`, `paging` | 36, 37, 39 to 42 |
| `csrc/amd/checks_primeq.hpp` | check `primeq` (stub from 34a) | 46 |
| `csrc/amd/checks_coissue.hpp` | deleted | 34a |
| `csrc/amd/arith_host.hpp`, `tests/amd/test_iq3_exact.cpp` | IQ3_XXS integer forms and the FP16 exactness test (35, built); row forms and the pre-signed table entry (35a) | 35, 35a |
| `tools/amd/probe_report.py`, `.github/workflows/amd.yml` | disassembly facts into `probes.json`, shipped with the executables | 36 |
| `csrc/engine_iq.cu`, `csrc/amd/snap_trace.hpp` | `--trace-tree-experts`, `--dump-idx` (AMD build only) | 43, built |
| `tools/amd/offline.py` | five offline analysers (44, built); fixes and four more (44a) | 44, 44a |
| `tools/amd/run.py`, `docs/amd/HOME_RUNS.md` | subcommands `day-one`, `offline`; N4 reads `meets_15pct`; steps 10 and 11 | 30a, 45 |

## Shared formats (additions)

**Tree log**: `<dir>/tree.jsonl`, written by the engine under `--trace-tree <dir>` through `TraceWriter`. One line per speculative round:

```json
{"step": 12, "kind": "tree", "pos": 345, "n": 8, "prompt": 0,
 "tok": [n ints], "parent": [n ints], "verify": [n ints],
 "cand_ids": [112 ints], "cand_logits": [112 floats],
 "out_ids": [3 ints], "hash": {}, "accepted": 3, "ms": 0}
```

- `kind`: `tree` (branched), `linear` (drafted chain), `lookup` (prompt-lookup burst; no `cand_*`).
- `n` is the verify length T: 2 to 8 on a drafted round, 8 to 128 on a `lookup` round. `tok`, `parent` and `verify` have `n` entries each. `tok[i]` is node i's token (node 0 is the anchor), `parent[i]` its parent (-1 for node 0, else `0 <= parent[i] < i`), `verify[i]` the target's argmax after node i's path.
- The source of `parent`, by round type. The record's `kind` is chosen by the same two host values the engine's own walk uses (`csrc/engine_iq.cu:4181`), so the log is the tree the engine walked:

| `kind` | Engine condition | `parent[i]` for i >= 1 | `tok` |
|---|---|---|---|
| `tree` | `is_tree_step` | `h_tree_pin->parent[i]`, widened from `int8_t`, for i < T (T is 4, 6 or 8) | `draft_blk[0..T)` |
| `linear` | `!got_lookup && !is_tree_step` | `i - 1` | `draft_blk[0..T)` |
| `lookup` | `got_lookup` | `i - 1` | `draft_blk[0..T)` |

  `h_tree_pin` is read on `tree` rounds only. `TreeSpecIQ::parent` is `int8_t[8]` (`csrc/model_format_iq.hpp:176`), a lookup round has T up to 128 and does not refresh it (`:4062-4076`), and a run with the tree off never copies it (`:4080-4099`, `:4163-4165`), so on the other two kinds it is stale, uninitialised or too short.
- `cand_ids` and `cand_logits` are the drafter's 7 x 16 candidates, row-major by block position.
- `out_ids` are the `accepted` ids the round committed. `prompt` counts `generate_spec` calls from 0; warmup is not logged.

**Router fields**: with `--trace-router`, each `verify` record of the step trace adds `"rr_hit": [39 ints]` and `"rr_act": [39 ints]`. Index `j` (0 to 38) is layer `L = j + 1` (1 to 39): `rr_act[j]` is the size of the union of layer L's actual routed experts over the round's T tokens, `rr_hit[j]` the size of (predicted union ∩ actual union). The prediction for layer L is layer L's router applied to layer L-1's router input. Layer 0 has no prediction and no entry; layer 39 has both.

**Prefill head**: with `--trace`, the `prefill` record of a prompt's last chunk also carries `out_ids` (1 id, the first generated token), `top64_ids` and `top64_logits` (1 row of 64 each): the head output of the last prompt token, which is the first generated token's logits. Earlier chunks' records are unchanged. This replaces "empty for `prefill`" in the Phase 0-1 format for that one record; `trace.compare` reads these keys with `.get`, so it compares them with no change.

**Capability line**: `<engine> --caps` prints one stdout line, `AMD_CAPS` followed by space-separated tokens, and exits 0 before any other check, file access or device call. After Task 29 the line is `AMD_CAPS trace-tree trace-router pf-elide-last pf-head`. An engine built before this addendum ignores `--caps`, fails on its default model path and prints no such line. The selftest needs no new line: `--list` already names its checks.

**New selftest checks**: `r5n`, `r11c`, `r12`, `r1m`, same JSON line as before. `--list` prints `r0 r1 r1b r1m r2 r3a r3b r4 r5 r5n r11 r11c r12`. The existing checks and the `risk` subcommand do not change.

**Revision 3 checks.** After Task 34 `--list` prints `r0 r1 r1b r1m r2 r3a r3b r4 r5 r5n r11 r11c r12 dot2 cgemm coissue handoff ntload phase iu4ord hwid paging`. After Task 34a it prints `r0 r1 r1b r1m r2 r3a r3b r4 r5 r5n r11 r11c r12 dot2 cgemm primeq handoff ntload phase iu4ord hwid paging`. Every target is a boolean inside `metrics`. A check whose builtin is missing prints `"has_<name>": false` in `metrics` with `pass: true`.

**Probe file**: `probes.json`, written in CI by `tools/amd/probe_report.py` from the disassembly of the selftest's device code (`llvm-objdump -d -C --no-show-raw-insn --mcpu=gfx1100`) and shipped beside the executables:

```json
{"source": "linux",
 "kernels": {"k_amd_fc_dot2<4>": {"dual_dot2acc_both": 6, "dual_dot2acc_one": 0, "dot2acc": 0, "dual_any": 14}},
 "nt_bits": ["slc"], "nt_loads": 4, "handoff_inv": true, "hwid_reg": true}
```

- `kernels`: one entry per kernel whose name starts with `k_amd_fc_` or `k_amd_cgemm_`, one per template instance. `dual_dot2acc_both` counts lines where both halves of a `v_dual_... :: v_dual_...` pair are `dot2acc_f32_f16`; `dual_dot2acc_one` lines where exactly one half is; `dot2acc` unpaired `v_dot2acc_f32_f16`; `dual_any` every `v_dual_` line.
- `nt_bits`: the sorted set of `glc`, `slc`, `dlc` found on the `global_load_` and `flat_load_` lines of `k_amd_nt_stream`; `[]` when those loads carry none. `nt_loads` is the number of such lines. Scalar `s_load_` lines (kernel arguments) are not loads here. gfx1100 does not print `th:` operands; those are gfx12.
- `handoff_inv`: `k_amd_handoff` contains `buffer_gl1_inv` directly followed by `buffer_gl0_inv`.
- `hwid_reg`: `k_amd_hwid` contains `HW_REG_HW_ID1`.
- A kernel that is absent gives `null` for its facts, not 0 or `false`.
- `source` is `windows` when the Windows job could disassemble its own build, else `linux`. Every entry is a compile fact, not a performance result. Only `nt_bits` feeds a verdict.

**Per-node experts** (as built, Task 43): with `--trace-tree-experts`, each `tree` and `linear` record of `tree.jsonl` adds `"ex": [n x 40 x 8 ints]`: node i, layer L, router slot j at index `(i * 40 + L) * 8 + j`. The engine's layer-major slots are transposed by `q4amd::tree_experts`. `lookup` records carry no `ex`.

**Indexer dump** (as built, Task 43): `--dump-idx <dir>` with `--dump-idx-at a,b` (default `65536,262144`) writes one pair of files per QSA index 0 and 9 (model layers 3 and 39) and per threshold, at the first non-verify step whose position is at or past the threshold: `idx_q<qsa index>_p<threshold>.json` and `.bin`.

- The JSON is `{"groups": G, "queries": B, "pos": P, "sections": {"keys": {"offset", "length"}, "key_scales": ..., "queries": ..., "query_scales": ..., "scores": ..., "selected": ...}}`, offsets and lengths in bytes. `P` is the real position of the step's first token; the file name carries the threshold. `B` is the step's token count: 1 on a decode step, a chunk on a prefill step. `G` is `(P + B) / 4`.
- The `.bin` holds, in that order: keys `int8[G][128]`, key scales `float32[G]`, queries `int8[B][4][128]`, query scales `float32[B][4]`, scores `float32[B][G]`, selected `int32[B][512]`. Little-endian. Query i sits at position `P + i` and has `(P + i + 1) / 4` valid groups; score columns past that hold `-1e30`; unused selection slots hold -1.
- Sizes: a 2,048-token chunk at 65,536 is 134 MB of scores; a 1,024-token chunk at 245,760 is 252 MB. The analysers read by offset and sample queries.

---

### Task 24: Tree oracle analyser (local)

**Files:**
- Create: `tools/amd/tree_oracle.py`
- Test: `tests/test_amd_tree_oracle.py`

**Interfaces:**
- Consumes: the tree log format above.
- Produces:
  - `read_tree(dir) -> list[dict]`: `ValueError("tree.jsonl line N: <reason>")` on malformed JSON, a missing key, or lengths that disagree (`tok`, `parent`, `verify` of length `n`; `cand_*` of length 112 unless `lookup`; `out_ids` of length `accepted`), a `kind` outside the three, `n` outside 2 to 128, or a bad parent (`parent[0] != -1`, or `parent[i]` outside `0 .. i - 1`).
  - `walk(tok, parent, verify) -> list[int]`: the engine's rule (`csrc/engine_iq.cu:4187-4213`). Start at node 0; emit `verify[cur]`; move to the lowest-index child of `cur` whose token equals it; stop when there is none. Returns the emitted ids.
  - `streams(records) -> dict[int, list[int]]`: per prompt, the concatenated `out_ids`. `ValueError("prompt P step S: replay gives A, log says B")` when `walk` disagrees with a record's `out_ids`.
  - `oracle_len(cand_ids, truth) -> int`: `1 +` the number of leading positions j with `truth[j]` in candidate row j; at most 8. This is the best any re-ranking of the same candidates can accept with 8 nodes, since a chain along the target's own tokens is then the best tree.
  - `build_tree(cand_ids, scores, anchor, n_nodes=8, temp=1.25, decay=0.95, max_width=4) -> (tok, parent)`: best-first, as the engine's selector. `scores(parent_tok, depth) -> list[16]`. A child's probability is `p(parent) * decay * softmax(scores / temp)[k]`; repeatedly add the unused (node, k) of highest probability among nodes of depth under 7 with fewer than `max_width` children, ties to the lower node then the lower k.
  - `accepted_on(tok, parent, truth) -> int`: accepted length of a tree when the target emits `truth`.
  - `analyse(records, folds, kill_pct=5.0) -> dict`. `folds` is a list of `(fit_prompts, eval_prompts)`; `ValueError` when a fold's two sets overlap or a prompt is evaluated in two folds. Rounds are pooled over the folds, and a round is always scored with bigram counts fitted on its own fold's `fit_prompts`. For each drafted round of an eval prompt whose stream has 7 more tokens after its start (`truth`): `baseline` is the logged `accepted`; `unary_sim` is `build_tree` on the logits alone; `bigram_sim[lam]` for `lam` in `(0.5, 1.0, 2.0)` adds `lam * log((c(parent, cand) + 1) / (c(parent) + 16))`, with counts from the streams of `fit_prompts`; `oracle` is `oracle_len`. Result keys: `rounds`, `lookup_rounds`, `tail_rounds`, `above_oracle_rounds`, the four means, `oracle_gain_pct` and `bigram_gain_pct` (against `baseline`, on the same rounds), `p8` (share of rounds with `accepted == 8`, the first input of N3), `miss_depth_hist` (8 bins: first position whose target token is outside the 16; bin 7 is none), `kill_pct`, `verdict`.
  - `verdict`: `no_data` when `rounds < MIN_ROUNDS` (500); else `drop` when `oracle_gain_pct < kill_pct`; else `keep`.
  - `analyse_dir(dir, kill_pct=5.0) -> dict`: `read_tree`, then two folds: even prompts scored with counts from odd ones, and odd prompts with counts from even ones. Every prompt is scored and none with counts from itself. (Scoring the even half alone left the chat set at about 410 rounds, under `MIN_ROUNDS`.)
  - The module runs on the Python 3.12 of the `host-cpp` runner as well as 3.13: no syntax or stdlib call newer than 3.12.
  - CLI: `python -m tools.amd.tree_oracle DIR --out result.json [--kill-pct 5.0]`; exit 1 with the error on stderr, else 0 whatever the verdict.

- [ ] **Step 1: Write the failing test** (records built in the test)

```python
def test_walk_follows_matching_child(self):
    self.assertEqual(T.walk([10, 11, 12, 13], [-1, 0, 0, 2], [12, 0, 13, 7]), [12, 13, 7])
def test_walk_stops_without_child(self):
    self.assertEqual(T.walk([10, 11], [-1, 0], [99, 5]), [99])
def test_replay_mismatch_names_prompt_and_step(self):   # ValueError contains "prompt 0 step 3"
def test_truncated_last_line_names_line(self):          # ValueError contains "line 4"
def test_wrong_cand_length_rejected(self):
def test_bad_parent_rejected(self):                     # parent[2] == 2, and parent[0] == 0: ValueError names the line
def test_lookup_record_of_128_nodes_replays(self):      # n = 128, chain parents, no cand_*: streams() accepts it
def test_oracle_len(self):          # truth in rows 0 and 1, not 2 -> 3; in all 7 -> 8; not in row 0 -> 1
def test_build_tree_width_and_ties(self):   # equal scores: 8 nodes, root has 4 children, lowest k first
def test_build_tree_prefers_high_logit(self):
def test_bigram_moves_seen_pair_up(self):   # equal logits, pair (5, 9) seen in fit streams -> 9 is the first child of 5
def test_fit_and_eval_overlap_rejected(self):
def test_prompt_in_two_eval_sets_rejected(self):
def test_analyse_dir_scores_every_prompt(self):         # 4 prompts: rounds counts all four; a pair seen only in prompt 0 does not move prompt 0's own tree
def test_tail_and_lookup_rounds_counted_not_scored(self):
def test_baseline_above_oracle_counted(self):           # above_oracle_rounds == 1
def test_verdict_threshold(self):   # 600 rounds: gain 4.9 -> "drop", gain 5.0 -> "keep"
def test_verdict_no_data_under_500_rounds(self):
def test_cli_writes_result_and_exits_zero_on_drop(self):
```

- [ ] **Step 2: Run** `python -m unittest tests.test_amd_tree_oracle -v` (local). Expected: FAIL, module missing.
- [ ] **Step 3: Implement `tools/amd/tree_oracle.py`.**
- [ ] **Step 4: Run** again. Expected: 19 tests OK.
- [ ] **Step 5: Commit** `git commit -m "Add the tree log analyser with oracle and bigram baselines"`

### Task 25: Host arithmetic for the new checks, and the IQ3_XXS grid test (CI)

**Files:**
- Modify: `csrc/amd/arith_host.hpp`
- Create: `tests/amd/test_iq3xxs_grid.cpp`
- Test: `tests/amd/test_arith_host.cpp` (added cases)

**Interfaces:**
- Produces, in `q4amd`:
  - `Q4AMD_FN int q4_dot_ref(const uint8_t* q, const int8_t* x, int k)`: sum of `(q[i] - 8) * x[i]`, one Q4_0 nibble (0 to 15) per byte of `q`.
  - `Q4AMD_FN int q4_dot_nib(const uint8_t* q, const int8_t* x, int k)`: the same value from unsigned nibble planes. With `u = x + 128`, `uh = u >> 4`, `ul = u & 15`: `16*S(q*uh) + S(q*ul) - 8*(16*S(uh) + S(ul)) - 128*S(q) + 1024*k`. The spec's signed-high, unsigned-low split cannot share one WMMA operand, because the sign flag is per operand; this biased form keeps both planes unsigned.
  - `inline float topk512_carry(const float* scores, uint32_t n_groups, float t0, uint32_t* out512, bool* second_pass)`: keeps groups with `score >= t0`; with at least 512 kept, selects among them by the rule of `topk512_exact`; otherwise sets `*second_pass` and calls `topk512_exact`. `out512` always equals `topk512_exact`'s. Returns the 512th best score, or `-inf` when `n_groups < 512`.
- `tests/amd/test_iq3xxs_grid.cpp` needs no product code: it reads `q4iq::h_iq3xxs_grid` from `csrc/ggml_iq_tables_host.hpp`.

- [ ] **Step 1: Write the failing tests**

```cpp
// test_arith_host.cpp
// q4_dot_nib == q4_dot_ref on 100,000 random (q, x) of k = 4096, and at q all 0, q all 15, x all -128, x all 127
// topk512_carry: out512 == topk512_exact for t0 in {-inf, the median score, the 512th score, nextafter(512th, +inf), +inf, NaN},
//   on n = 65536 random scores, all-equal scores and n = 100; second_pass is false for t0 <= the 512th score, else true;
//   the return value equals the 512th of a stable sort
// test_iq3xxs_grid.cpp
// every byte of every h_iq3xxs_grid word is one of 4, 12, 20, 28, 36, 44, 52, 62
// for each such magnitude g and sign s, w = s*g: k = g == 62 ? 7 : (g - 4) / 8, m = s > 0 ? k : -k - 1,
//   e = (w == 62) - (w == -62); CHECK(w == 8*m + 4 + 2*e) and CHECK(-8 <= m && m <= 7)
// prints the count of 62 bytes in the table
```

- [ ] **Step 2: Commit and push** `git commit -m "Add failing host tests for nibble dots and threshold carry"`. Verify (CI): `host-cpp` red on the missing functions; `test_iq3xxs_grid` passes at once. If the grid test fails, stop: N6's weight map in the techniques document is wrong and must be corrected first.
- [ ] **Step 3: Implement** the three functions.
- [ ] **Step 4: Commit and push** `git commit -m "Add nibble-plane Q4 dot and threshold-carry top-512"`. Verify (CI): `host-cpp` green on g++ and cl.

### Task 26: Load-ahead claim and host mailbox on the tape (CI)

**Files:**
- Modify: `csrc/amd/tape.hpp`
- Test: `tests/amd/test_tape.cpp` (added cases; the existing 20-run and ThreadSanitizer steps cover them)

**Interfaces:**
- Starts from `tape.hpp` as of commit `32c69e1` (branch `amd/fix4-g1`): `A::now()` in both policies and `tape_wait(TapeState*, uint32_t dep_stage, uint64_t stall_ticks)`. If the file still declares `tape_wait(..., uint32_t max_polls)`, stop and report: that commit has to be on the branch first.
- Produces, in `q4amd`:
  - `HostAtomics::cas_relaxed(uint32_t* p, uint32_t expect, uint32_t desired) -> bool`, and the same member on `DeviceAtomics`.
  - `template <class A> int load_claim(TapeState* s, uint32_t* next_load, const TapeTask* loads, uint32_t n_loads)`: a LOAD task reuses `TapeTask`: `stage` is the stage that will use the bytes, `dep_stage` is its gate. Returns the index at `*next_load` when its gate stage is fully published (or is `TAPE_NO_DEP`) and the compare-and-swap succeeds; advances past loads whose own `stage` is already complete; returns -1 otherwise. It never waits. The gate bounds the bytes loaded ahead.
  - R12 tape constants and work: `R12_PAIRS = 64`, `R12_WIDE_TASKS = 320`, `R12_TASK_WORDS = 15360` (60 KiB; 320 tasks are 18.75 MiB, the spec's "20 MB of loads"). Stage `2p` is narrow (one task), stage `2p + 1` is wide and depends on it; the LOAD tasks of wide stage `s` are gated on stage `s - 2`. `uint32_t r12_wide(uint32_t stage, uint32_t item, const uint32_t* w, uint32_t n, uint32_t dep)` returns `sum(w[i] * (2*i + 1)) + dep * 0x9E3779B9u + stage * 0x85EBCA6Bu + item` (wrapping; order-free, so a workgroup may sum in any split). `uint32_t r12_narrow(uint32_t stage, const uint32_t* prev, uint32_t n_prev, uint32_t iters)` is `synth_task(stage, 0, prev, n_prev)` followed by `iters` rounds of `h = (h ^ (h >> 15)) * 0x2C1B3C6Du`.
  - Mailbox: `constexpr uint32_t MBOX_WORDS = 2304` (8 tokens x 16 rows x 72 B); `struct Mailbox { uint32_t req_seq, rep_seq; uint32_t ids[8]; uint32_t reply[MBOX_WORDS]; };` Every word of it is shared by two sides, so every read and write of `ids` and `reply`, on either side, goes through the policy (`A::load_relaxed`, `A::store_relaxed`), never a plain access: on the device that is what makes the load skip the stale L0 and GL1 copies, and on the host it is what ThreadSanitizer checks.
    - `uint32_t mbox_word(uint32_t seq, const uint32_t* ids8, uint32_t i)`: the expected reply word.
    - `template <class A> void mbox_post(Mailbox* m, const uint32_t* ids8)`: writes the ids, then adds 1 to `req_seq` with release.
    - `template <class A> bool mbox_wait(Mailbox* m, TapeState* s, uint32_t seq, uint64_t stall_ticks, uint64_t* wait_ticks)`: the wait rule of `tape_wait` since commit `32c69e1` (rationale: `.superpowers/sdd/2026-12-14-amd-7900xtx-phase0-1/fix4-g1-report.md`, item 4). It is bounded by device time without progress and never by a poll count; there is no `max_polls`.
      - Ends true once `rep_seq >= seq` (then acquire). Ends false at once when `s->abort` is set. Ends false, setting `s->abort`, once `rep_seq` has not moved for `stall_ticks` of `A::now()`.
      - **Progress signal:** `rep_seq`, the word the host adds 1 to after it has filled `reply`. Any change resets the stall count, so a waiter behind several outstanding requests is not aborted while the host keeps answering. `next_task` is not a signal here: the tape may run on while the host is dead.
      - **Cap:** each poll adds `min(dt, stall_ticks / 1024 + 1)` to the stall count, `dt` being the `A::now()` time since the previous poll, so a queue-wide preemption or a descheduled host test thread counts as one small gap and cannot trip the limit. The cap can delay an abort, never cause one.
      - `stall_ticks == 0` keeps `tape_wait`'s meaning: fail an unanswered request at once, pass an answered one.
      - `*wait_ticks` is `A::now()` at return minus `A::now()` at entry (uncapped; it is a measurement, not the bound).
      - Callers pass the limit R1b passes: 20 ms of device time, `stall_ticks = wall_clock_khz * 20` with the rate from `hipDeviceAttributeWallClockRate`.
    - `template <class A> uint32_t mbox_bad(Mailbox* m, uint32_t seq)`: count of reply words that differ from `mbox_word`, reading `m->ids` and `m->reply` with `A::load_relaxed`. The pointer is not `const`: `load_relaxed` takes `uint32_t*` in both policies (`csrc/amd/tape.hpp:25`, `:41`), and those two members are not changed here.
    - `template <class A> bool mbox_serve(Mailbox* m, uint32_t* served)`: host side; when `req_seq > *served`, fills `reply` for the next sequence, adds 1 to `rep_seq` with release, returns true.
  - Under `__HIPCC__`: `struct DeviceSysAtomics`, the members of `DeviceAtomics` at `__HIP_MEMORY_SCOPE_SYSTEM`, for words the CPU also reads and writes.

- [ ] **Step 1: Write the failing tests**

```cpp
// load_claim: one thread claims loads in order; a load whose gate is unpublished returns -1 and leaves next_load unchanged;
//   publishing the gate makes it claimable; a load whose own stage is complete is skipped
// R12 tape with small sizes (8 pairs, 16 wide tasks of 64 words), 1, 2, 7 and 64 threads, in three modes
//   (no loads; preload of the claimed task; LOAD tasks taken while waiting): identical outputs in every run,
//   equal to a straight-line computation; every LOAD claimed at most once; no LOAD claimed before its gate stage is complete
// mailbox: a device-role and a host-role thread complete 100,000 round trips with mbox_bad == 0 every time;
//   with the Scripted clock policy of the tape_wait tests: with no server, mbox_wait returns false and sets abort when the stall count reaches stall_ticks, not before;
//   rep_seq moving from seq - 3 to seq - 2 at tick 50 and to seq - 1 at tick 120, limit 100: the wait aborts at exactly tick 220;
//   a host that answers after 1,000 ticks while rep_seq moves every 50 passes against a 100-tick limit;
//   a clock jump of 100 limits between two polls does not end the wait (it counts as one gap of stall_ticks / 1024 + 1);
//   next_task moving with rep_seq still does not reset the count; stall_ticks 0 fails an unanswered request at once;
//   wait_ticks equals the scripted clock's advance over the call;
//   a reply filled for seq - 1 gives mbox_bad == MBOX_WORDS
//   mbox_bad<HostAtomics> compiles against a non-const Mailbox and the ThreadSanitizer run reports no race on ids or reply
```

- [ ] **Step 2: Commit and push** `git commit -m "Add failing load-ahead and mailbox tape tests"`. Verify (CI): `host-cpp` red.
- [ ] **Step 3: Implement** in `tape.hpp`.
- [ ] **Step 4: Commit and push** `git commit -m "Add load-ahead claim and host mailbox to the tape"`. Verify (CI): `host-cpp` green, the 20 runs and the ThreadSanitizer run included.

### Task 27: Tree log flag in the engine (CI)

**Files:**
- Modify: `csrc/amd/snap_trace.hpp`
- Modify (under `#ifdef Q4_AMD_HIP`): `csrc/engine_iq.cu` at the members `:758-767`, the round block `:4245-4291`, the flags `:4666-4681`, the argument checks `:4685-4702`, the writer open `:4755-4759`, the warmup exchange `:4821-4829`
- Modify: `.github/workflows/amd.yml` (the "Cross-check trace and snapshot writers" step gains one line)
- Test: `tests/amd/test_snap_trace.cpp`, `tests/amd/test_engine_flags.sh`

**Interfaces:**
- Consumes: `tools/amd/tree_oracle.py` CLI (Task 24); the round's host values `draft_blk`, `verify_ids`, `emitted`, `n_acc`, `T`, `is_tree_step`, `got_lookup`, and `h_tree_pin->parent` on `tree` rounds only; `d_df_top16_i`, `d_df_top16_v`.
- Produces:
  - `TraceWriter::open(const std::string& dir, std::string& err, const char* name = "steps.jsonl")` and `void num(const char* key, long long v)`.
  - In `q4amd`, `csrc/amd/snap_trace.hpp`: `inline void tree_parents(int* out, int n, const int8_t* tree_parent8)`. `out[0] = -1`. For `i >= 1`: `tree_parent8[i]` when the pointer is not null and `i < 8`, else `i - 1`. It never reads past `tree_parent8[7]`. This host function is the only place a parent is chosen, so the rule is tested in `host-cpp`.
  - The engine's record, per round: `kind` is `got_lookup ? "lookup" : is_tree_step ? "tree" : "linear"`; `parent` is `tree_parents(par, T, is_tree_step ? h_tree_pin->parent : nullptr)` with `int par[128]`; `tok` is `draft_blk[0..T)`, `verify` is `verify_ids[0..T)`, `out_ids` is `emitted[0..n_acc)`. This is the table in "Shared formats". `h_tree_pin` is not touched on a `linear` or `lookup` round.
  - Engine flag `--caps` (AMD build): prints `AMD_CAPS trace-tree` on stdout and exits 0, before any other check, file access or device call. Tasks 28 and 29 append their tokens to the same line.
  - Engine flag `--trace-tree <dir>` (AMD build): one tree-log record per round of `generate_spec`, in the format above, written after the round's verify sync. `cand_*` are copied from the device with a synchronous copy, as `conf` is at `:4249`. It is independent of `--trace` and adds no kernel.
  - Errors before `eng.init`. In the argument checks (`:4685-4702`, before the file checks): `allow_sampling` set by the argument loop (`--allow-sampling`, `--temp` above 0, or a penalty flag) exits 1 with `ERROR: --trace-tree needs greedy decoding`, because `verify_ids` is filled only on the greedy path. The tree writer is opened last, straight after `trace.open` at `:4755-4759` and so after the model, PLE and drafter file checks (`:4745-4753`): a directory that cannot be opened exits 1 with the writer's message, and a command that fails earlier never creates or truncates `tree.jsonl`.

- [ ] **Step 1: Write the failing tests.**
  - `test_snap_trace.cpp`: `open(dir, err, "tree.jsonl")` writes that file and the default still writes `steps.jsonl`; `num("prompt", 3)` adds `, "prompt": 3`. `tree_parents`: a null pointer with `n = 8` gives `-1, 0, 1, ..., 6`; a null pointer with `n = 128` gives `out[127] == 126`; the tree `{-1, 0, 0, 2, 2, 0, 5, 5}` with `n = 8` comes back unchanged, and with `n = 6` its first six; a non-null pointer with `n = 16` gives the tree for `i < 8` and `i - 1` from 8 on (under AddressSanitizer or with the array at the end of a page, no read past element 7). `--emit <dir>` also writes a `tree.jsonl` of three records built through `tree_parents`: `tree` (n = 8, the tree above), `linear` (n = 6) and `lookup` (n = 16, no `cand_*`), whose `out_ids` satisfy the walk rule.
  - `test_engine_flags.sh`. Every case that must get past the file checks passes `--model "$tmp/m" --ple-gguf "$tmp/m"`, as `trace_dir` does at line 49: `check tree_dir has '/proc/nonexistent/x' --trace-tree /proc/nonexistent/x --model "$tmp/m" --ple-gguf "$tmp/m"`; `check tree_greedy line 'ERROR: --trace-tree needs greedy decoding' --trace-tree "$tmp" --temp 0.7` (an argument check, so no model is needed); `tree_kept`, the twin of `trace_kept` at lines 74 to 77: a `tree.jsonl` holding `keep` in `$tmp/tt`, then `--trace-tree "$tmp/tt" --model /nonexistent` fails with `ERROR: file not found: /nonexistent` and the file still holds `keep`. Outside the `check` helper (it wants exit 1): `"$exe" --caps` exits 0 and its stdout is the one line `AMD_CAPS trace-tree`.
  - Workflow: in the "Cross-check trace and snapshot writers" step, after its last line, `python3 -m tools.amd.tree_oracle out --out out/tree.json` must exit 0. `python3`, as lines 76 to 78 of `amd.yml` use: `host-cpp` has no `setup-python` step, and none is added.
- [ ] **Step 2: Commit and push** `git commit -m "Add failing tree log tests"`. Verify (CI): `host-cpp` and `hip-linux` red.
- [ ] **Step 3: Implement** the writer change and the engine flag.
- [ ] **Step 4: Verify (local)** `python -m unittest tests.test_nvidia_isolation -v`. Expected: OK.
- [ ] **Step 5: Commit and push** `git commit -m "Log speculative trees with --trace-tree"`. Verify (CI): all jobs green.

### Task 28: Next-layer router recall (local, then CI)

**Files:**
- Modify: `tools/amd/trace.py` (`round_stats`)
- Modify (under `#ifdef Q4_AMD_HIP`): `csrc/engine_iq.cu` at the router `:2998-3027`, the verify record `:4260-4269`, the flags `:4666-4681`, the argument checks `:4685-4702`, the `--caps` line, init `:2348`
- Test: `tests/test_amd_trace.py`, `tests/amd/test_engine_flags.sh`

**Interfaces:**
- Consumes: the router fields above; `matmul_iq(lw.moe_router, d_mixed, d_q8_2048, ...)` at `:2998`; `k_router_topk8_1bar_iq`; the host-copy pattern of `amd_hyper_copy` (`:817`).
- Produces:
  - Engine flag `--trace-router` (AMD build; exits 1 with `ERROR: --trace-router needs --trace-u` without it; `--trace-u` is also what keeps the verify router on the path that fills `d_topk_ids`, `:3006`). The `--caps` line gains the token `trace-router`.
  - On verify steps (`is_verify`), inside the layer loop, with `l` the loop index (0 to 39). The two copies happen at different layers:
    - **Actual, at `l = 1 .. 39`**: after `k_router_topk8_1bar_iq` has filled `d_topk_ids` for layer `l` (`:3027`), copy its `B x 8` ids to host slot `act[l - 1]`. Layer 0's ids are not copied; layer 39's are.
    - **Prediction, at `l = 0 .. 38`**: apply `layers[l + 1].moe_router` to this layer's router input (the `matmul_iq` call of `:2998` with the next layer's weights and an output buffer of its own), then `k_router_topk8_1bar_iq` into id and weight buffers of its own, and copy the `B x 8` predicted ids to host slot `pred[l]`.
    - So slot `j` (0 to 38) holds layer `j + 1`'s actual ids, copied at `l = j + 1`, and its prediction, computed at `l = j`. The host slots are `39 x max_verify_T x 8` ints each, allocated at init, written with the copy pattern of `amd_hyper_copy`.
  - The verify record, after the round's sync, writes for each `j`: `rr_act[j]`, the number of distinct ids in `act[j]` over the round's `T` tokens, and `rr_hit[j]`, the number of those that are also in `pred[j]` over the same tokens. Both arrays always have 39 entries. No existing buffer is written, so token ids are unchanged.
  - `trace.round_stats` adds `"router_recall"` (sum of `rr_hit` over sum of `rr_act`, `None` when no record carries them) and `"router_recall_per_layer"` (39 values, or `[]`).

- [ ] **Step 1: Write the failing tests.** `tests/test_amd_trace.py`:

```python
def test_router_recall(self):          # two verify steps, rr_hit [8]*39 and [4]*39, rr_act [10]*39 -> 0.6, per layer 39 x 0.6
def test_router_recall_absent(self):   # no rr fields -> None and []
```

`test_engine_flags.sh`: `--trace $tmp --trace-router` exits 1 with the message above (an argument check, so no model is needed); `--caps` prints `AMD_CAPS trace-tree trace-router`.
- [ ] **Step 2: Run** `python -m unittest tests.test_amd_trace -v` (local). Expected: the two new tests FAIL.
- [ ] **Step 3: Implement** `round_stats`, then the engine flag.
- [ ] **Step 4: Run** the local test and `python -m unittest tests.test_nvidia_isolation -v`. Expected: OK.
- [ ] **Step 5: Commit and push** `git commit -m "Record next-layer router recall in the step trace"`. Verify (CI): all jobs green.

### Task 29: Prefill elision flag for the N5 equality test (CI)

**Files:**
- Modify (under `#ifdef Q4_AMD_HIP`): `csrc/engine_iq.cu`: after `k_qsa_idx_tail_commit` in the QSA block (`:2889-2892`), the prefill call and its record (`:3763`, `:3781`), `amd_record` (`:836-873`), the flags `:4666-4681`, the argument checks `:4685-4702`, the `--caps` line
- Test: `tests/amd/test_engine_flags.sh`

**Interfaces:**
- Produces:
  - Engine flag `--pf-elide-last` (AMD build), stored as `eng.amd_pf_elide`. In a prefill chunk that is not the last, layer 39 stops once its K, V and indexer keys are stored: the layer loop breaks there, so its attention, output projection and MoE do not run. The last chunk and every decode step run in full. This is N5 at chunk granularity, which is enough to test that nothing persistent reads the skipped outputs; the per-token form belongs to the Phase 2 prefill tape.
  - The gate is a member, `bool amd_elide_now`, that only `prefill` sets: `amd_elide_now = amd_pf_elide && !is_last` straight before its `forward_target_body` call at `:3763`, and `false` straight after it. `forward_target_body` tests that member alone at layer 39. It is never derived from `is_verify` or `run_lm_head`: `dump_logits` calls with both false (`:4493`) and then reads `d_normed` (`:4497-4501`), so that test would corrupt `--dump-logits` without a message. No other caller sets the member, so `dump_logits`, decode, verify and the captured step bodies (`:3566-3642`) always run layer 39 in full.
  - Refusals, in the argument checks before any device call, each `ERROR: --pf-elide-last cannot be used with <flag>` and exit 1: `--dump-expert-profile` (the profile would miss layer 39), `--dump-logits` (it needs layer 39's output for every token), `--trace-layers-step` (slot 40 of `layers_<N>.f32` is copied after layer 39, `:3308`, and would stay unwritten for an elided chunk).
  - **First-token logits for N5.** With `--trace`, the `prefill` record of the last chunk (`is_last`) carries `out_ids` (1 id), `top64_ids` and `top64_logits` (1 row), read from row 0 of `d_out_ids`, `d_topk_i` and `d_topk_v` after the chunk's sync: the "Prefill head" format above. They are valid there because the last chunk runs the head for one token (`lm_B = 1`, `:3314-3316`) and a traced run fills the top-64 rows on the greedy path (`:4437-4449`). `amd_record` gets a head-row count in place of its `head` flag's use of `n` (`:841-848`), so this record has `n = B` input ids and one head row; every other call keeps its rows. Earlier chunks pass no head rows, as today (`:3781`). `top64_logits` of this record is the field `experiments` compares for "first-token logits equal".
  - The `--caps` line gains `pf-elide-last pf-head` and is now `AMD_CAPS trace-tree trace-router pf-elide-last pf-head`.

- [ ] **Step 1: Write the failing test** in `test_engine_flags.sh`: the three refusals above, one `check ... line` each (`--dump-expert-profile "$tmp/p"`, `--dump-logits "$tmp/l"`, `--trace "$tmp" --trace-layers-step 0`); `--pf-elide-last --model /nonexistent` fails on the model; `--caps` prints exactly `AMD_CAPS trace-tree trace-router pf-elide-last pf-head`. The head rows cannot be run in CI (no device): `experiments` reports an error for N5 when they are absent (Task 33).
- [ ] **Step 2: Commit and push** `git commit -m "Add failing prefill elision flag test"`. Verify (CI): `hip-linux` red.
- [ ] **Step 3: Implement** the flag.
- [ ] **Step 4: Verify (local)** `python -m unittest tests.test_nvidia_isolation -v`. Expected: OK.
- [ ] **Step 5: Commit and push** `git commit -m "Add --pf-elide-last for the dead-output equality test"`. Verify (CI): all jobs green.

### Task 30: Selftest checks R5n and R11c (CI, then home)

**Files:**
- Modify: `csrc/amd/selftest_amd.cpp`
- Test: `tests/amd/test_selftest_cli.sh`

**Interfaces:**
- Consumes: `q4_dot_ref`, `q4_dot_nib`, `topk512_carry`, `idx_score`, `topk512_exact`; the existing `k_amd_idx_score`, `k_amd_idx_top512`, `live_cols`, `med3`.
- Produces:

| Check | What it does | `metrics` | Pass rule |
|---|---|---|---|
| `r5n` | (a) IU4 WMMA in registers, as `k_amd_wmma_iu8_reg` does for IU8. (b) One 256 MiB slab of Q4_0 nibbles, K = 4096, 8 token columns of int8: `k_amd_q4_iu4nib_stream` feeds 16 unsigned nibble columns to IU4 tiles and applies the correction terms of `q4_dot_nib` (row sums of `q` come from an untimed `k_amd_q4_rowsum`, as a load-time table would); `k_amd_q4_iu8_stream` unpacks the nibbles and uses 8 live IU8 columns | `tflops_wmma_iu4_reg_c4/c8/c16`, `ms_iu4nib`, `ms_iu8`, `speedup_nib`, `meets_1p6x`, `nib_ok` | both stream kernels equal `q4_dot_ref` on the first 2,048 rows, and the register result equals the host product |
| `r11c` | R11's keys, with queries that drift over 64 steps (each step rewrites 4 of every 128 query bytes). `k_amd_idx_score_carry` scores and keeps groups at or above `t0` (the previous step's 512th score minus a margin of 0, 2 or 5 percent of its magnitude) in lists of at most 4,096; `k_amd_idx_top512_cand` selects among them. A list with fewer than 512 or more than 4,096 entries takes the existing two kernels and counts as a second pass. Step 0 is excluded from the rate | per size and margin: `ms_256k_m0/m2/m5`, `ms_512k_m0/m2/m5`, `second_pass_rate_*`; `best_margin_pct`, `within_rate` (rate under 0.05), `identical` | every selection equals the existing exact device path, and equals `topk512_carry` on the host for steps 0, 1 and 63 at margin 0 |

- Neither check is record-only. Each sizes its buffers from free VRAM minus 1,024 MiB and fails with `not enough free VRAM` in `note` when short.

- [ ] **Step 1: Write the failing test** in `test_selftest_cli.sh`: `--list` prints `r0 r1 r1b r2 r3a r3b r4 r5 r5n r11 r11c`; with no device `--check r0,r5n,r11c` prints three lines, the last two refused.
- [ ] **Step 2: Commit and push** `git commit -m "Add failing R5n and R11c CLI test"`. Verify (CI): `hip-selftest` red.
- [ ] **Step 3: Implement** the two checks.
- [ ] **Step 4: Commit and push** `git commit -m "Add nibble-column and threshold-carry selftest checks"`. Verify (CI): all jobs green; every new `k_amd_*` kernel has zero scratch in `spills_selftest.md`.

### Task 30a (fix): judge N4 on streamed data (CI)

Task 30 is built. This is a fix on that code, on branch `amd/p1b`.

**What is wrong.** `r5n` already times the two streamed kernels on a 256 MiB slab, well past the 96 MB cache (`ms_iu4nib`, `ms_iu8`). But its target is `meets_1p6x`, and 1.6x is the ratio of the register-only IU4 and IU8 rates. Streamed data is bound partly by bytes, so 1.6x is the wrong bar there and N4 would be dropped for the wrong reason. The decision number is 15% on the streamed pair (techniques document, technique 13; Neon's bar).

**Files:**
- Modify: `csrc/amd/selftest_amd.cpp` (the `r5n` metrics line, and one metric in `r5`)
- Modify: `tools/amd/run.py` (`_TARGETS`)
- Test: `tests/test_amd_run_subcommands.py`, `tests/amd/test_selftest_cli.sh` (no change expected)

**Interfaces:**
- `r5n` `metrics` gains `meets_15pct`: `ms_iu8 >= 1.15 * ms_iu4nib`. `meets_1p6x` and `speedup_nib` stay, as records. `tflops_wmma_iu4_reg_c4/c8/c16` stay: they are the register figures.
- `r5` `metrics` gains three entries. `tflops_wmma_f16_reg_c16_sus`: `k_amd_wmma_f16_reg` launched back to back for 3 s, `iters` chosen from the first timing so a launch takes at most 100 ms; the value is the median over the launches that end in the last second, scaled as `tflops_wmma_f16_reg_c16` is. `meets_93tflops`: that value `>= 92.6`. `meets_105tflops`: that value `>= 105`, a record only. `r5`'s pass rule does not change. This is the first day-one test (spec section 6, C20); Task 45 reads `meets_93tflops`. The bar is 92.6 because 105 assumes a 2.5 GHz clock the card may not hold.
- `run.py`: the `n4` entry of `_TARGETS` reads `meets_15pct`. A selftest line without it gives `no_data` with the error `no meets_15pct`, as `_target` already does.
- The pass rules of `r5n` and `r5` are not touched.

- [ ] **Step 1: Write the failing tests.** In `tests/test_amd_run_subcommands.py`: `test_experiments_n4_reads_meets_15pct` (double prints `meets_1p6x: false, meets_15pct: true`, verdict `keep`); `test_experiments_n4_old_selftest_is_no_data` (no `meets_15pct`, verdict `no_data`). Update the doubles of `test_experiments_records_checks_and_verdicts` and `test_experiments_missed_targets_are_drops` to print `meets_15pct`.
- [ ] **Step 2: Run** `python -m unittest tests.test_amd_run_subcommands -v` (local). Expected: the two new tests FAIL.
- [ ] **Step 3: Implement** the three one-line changes.
- [ ] **Step 4: Run** `python -m unittest discover -s tests -v` (local). Expected: all OK.
- [ ] **Step 5: Commit and push** `git commit -m "Judge the nibble-column check at 15 percent on streamed data"`. Verify (CI): all jobs green.

### Task 31: Selftest check R12, cross-workgroup second touch and the load-ahead tape (CI, then home)

Rewritten in revision 2 (28 KiB loads, one dispatch) and made exact in revision 3. Spec: technique 4, collectors C2 and R12.

**Files:**
- Modify: `csrc/amd/checks_r12.hpp` (replaces the stub)
- Test: `tests/amd/test_selftest_cli.sh` (one line)

**Interfaces:**
- Consumes: `load_claim`, `r12_wide`, `r12_narrow`, `tape_claim`, `tape_wait` (R1b's `stall_ticks`: 20 ms of device time, never a poll count), `tape_publish`, `DeviceAtomics`, the selftest helpers (`DMem`, `timed`, `fill`, `download`, `Fail`, `occ_grid`), `wall_clock64()` and `hipDeviceAttributeWallClockRate` as R1b uses them. It does not use `hwid` or any builtin probe.
- Grid: `occ_grid(x, <kernel>, 256)` workgroups of 256 threads (Task 34a: `occ * x.cus` from the occupancy query; fails with `no occupancy`). `occ` and `workgroups` go into `metrics`. Call it `n`. `n` is rounded down to a multiple of 4.
- Device sizes are local to this header: `R12D_TASK_WORDS = 7168` (28 KiB), `R12D_WIDE_TASKS = 672` (18.375 MiB per wide stage), `R12D_PAIRS = 64`. Task 26's 60 KiB constants stay for the host test and are not used on the device.
- Memory: read free VRAM first, as R5 does. Part 1 needs 96 MiB + 512 MiB + 512 MiB; part 2 needs 1.2 GiB plus the tape arrays. Part 1 is freed before part 2. When either does not fit in free minus 1,024 MiB the check fails with `not enough free VRAM` in `note` and allocates nothing.
- **Part 1, second touch across workgroups.** `k_amd_touch_read(buf, words, traffic, traffic_words, mode, ctl, out)`, one launch per case.
  - Roles by workgroup index `w`: `w % 4 == 0` toucher number `w / 4`; `w % 4 == 1` reader number `w / 4`; `w % 4 >= 2` traffic. There are `q = n / 4` touchers and `q` readers.
  - The buffer is cut into `q` equal parts of whole 16-byte words. Toucher `i` reads part `i`. Reader `j` reads part `(j + q / 2) % q`: a part another workgroup touched. Each of the 256 threads reads every 256th `uint4` of its part and adds the four words to a sum.
  - `ctl` holds three counters, each on its own 256-byte line: `ready`, `done`, `abort`. A toucher adds 1 to `ready` with a device-scope release add when it has finished. In the cold case (`mode` 0) a toucher reads nothing and adds 1 at once. A reader waits until `ready == q` by `tape_wait`'s rule, then reads, then writes `out[j] = {sum, start_tick, end_tick}` from `wall_clock64()` around the read alone, then adds 1 to `done`.
  - Traffic workgroups run only in `mode` 2. They start at launch and stream their share of the 512 MiB traffic buffer in a loop. The loop ends when `done == q`, when `abort` is set, or after 100 ms of their own device time, whichever is first. Their sums are written to `out` so the loads cannot be removed.
  - Cases, per size of 4, 16, 64 and 96 MiB: `cold` (mode 0), `touched` (mode 1), `touched_traffic` (mode 2). Before each launch an untimed launch streams the 512 MiB eviction buffer. 5 launches per case.
  - One launch's rate is the bytes all readers read, over (latest reader end minus earliest reader start). A case's `gbps_*` is the median of its 5 launches.
  - HIP gives no control over which WGP runs a workgroup. `placement` is the string `"unknown"`, always.
  - `metrics`: `gbps_cold_<mib>`, `gbps_touched_<mib>`, `gbps_touched_traffic_<mib>`, `touch_ratio_<mib>` (touched under traffic over cold), `meets_touch_1p3x` (`touch_ratio_16 >= 1.3`), `evict_mib`, `placement`, `occ`, `workgroups`.
- **Part 2, the load-ahead tape at real occupancy.** `k_amd_tape_load(..., int mode)`, one launch per tape, the same `n` workgroups of 256 threads, on a 1.2 GiB weight buffer (64 wide stages of 18.375 MiB).
  - The LDS array is 28 KiB and is declared in every mode, so occupancy is equal. CI prints the kernel's VGPR count from the spill report.
  - Mode 0 (off): a workgroup claims a wide task, waits for its narrow stage with `tape_wait`, then computes `r12_wide` from memory.
  - Mode 1 (own tile): it claims a wide task. If the narrow stage is not published yet it copies the task's 28 KiB into LDS first, then waits, then computes from LDS. If the stage is already published it computes from memory with no copy.
  - Mode 2 (touch): it claims a wide task. While the narrow stage is not published it takes LOAD tasks with `load_claim` and reads their bytes, xor-folding them into `sink[w]`, a device word per workgroup, so the loads stay. With no LOAD to take it polls. Then it computes from memory. It never copies to LDS.
  - Each workgroup adds the ticks between claiming a wide task and seeing its narrow stage published to a per-mode sum, with a count: the barrier wait.
  - `narrow_iters`: an untimed kernel runs `r12_narrow` on one workgroup at 1,000 and at 100,000 iterations; a straight line through the two times gives the count for 20 us. The measured time is `narrow_us`.
  - 20 launches per mode, the modes interleaved, median per mode. `saving_pct_<mode>` is `100 * (1 - ms_<mode> / ms_off)`.
  - `metrics`: `lds_kib` (28), `narrow_us`, `ms_off`, `ms_lds`, `ms_touch`, `saving_pct_lds`, `saving_pct_touch`, `barrier_us_off`, `barrier_us_lds`, `barrier_us_touch` (means), `meets_25pct` (`max(saving_pct_lds, saving_pct_touch) >= 25`), `outputs_equal`, `aborts`.
- Pass: part 1's reader and traffic sums equal the host sums in every case; part 2's outputs are equal across the three modes, wide stages 1 and 3 equal the host's `r12_wide` values, zero aborts; no launch over 250 ms. No rate, time or `meets_*` is in the pass expression.
- Task 33's `n1_tape` verdict reads `meets_25pct`. Task 45 adds `n1_touch`, which reads `meets_touch_1p3x`.

- [ ] **Step 1: Write the failing test.** Task 34's CLI loop expects `not built` from the stub. Add to `test_selftest_cli.sh` one line: the `r12` line no longer contains `not built`.
- [ ] **Step 2: Commit and push** `git commit -m "Add failing R12 CLI test"`. Verify (CI): `hip-selftest` red.
- [ ] **Step 3: Implement** the header.
- [ ] **Step 4: Commit and push** `git commit -m "Add cross-workgroup second-touch and load-ahead tape check R12"`. Verify (CI): all jobs green; `k_amd_touch_read` and `k_amd_tape_load` have zero scratch; the VGPR count of `k_amd_tape_load` is in the report.

### Task 32: Selftest check R1m, the tape with a host mailbox on a real table (CI, then home)

Rewritten in revision 2 and made exact in revision 3. Spec: technique 3, collector C3.

**Files:**
- Modify: `csrc/amd/checks_r1m.hpp` (replaces the stub)
- Test: `tests/amd/test_selftest_cli.sh` (three lines)

**Interfaces:**
- Consumes: Task 26's mailbox as built, unchanged: `Mailbox`, `mbox_post` (release store of `req_seq`), `mbox_wait`, `mbox_word`, `mbox_serve`, `DeviceSysAtomics`; R1b's tape functions, task layout, expected checksums and host loop; `hipHostMalloc` with the mapped flag, as R3a uses it. `mbox_bad` is not called on the device: its 2,312 serial loads over PCIe would take 1 to 2 ms.
- `r1m --minutes N [--table FILE | --table-mib M] [--hold-mib H] [--workgroups a,b,c]`. Task 34 and 34a parse the options.
- **The host table.** With `--table FILE` the check maps that file read-only and unpinned (`CreateFileMappingW` and `MapViewOfFile` under `#ifdef _WIN32`, `mmap` elsewhere). `run.py` passes the PLE GGUF, 10.73 GiB. Without it the check allocates `--table-mib` MiB (default 1024) of ordinary pageable memory and fills it once. The table is never page-locked and never mapped to the device.
  - **RAM held back.** Before anything else the check allocates and writes `--hold-mib` MiB of ordinary memory and keeps it until the end. `run.py` passes 8192. This stands for the rest of the engine, so the table competes for memory instead of resting in standby.
  - **Prefetch.** Then it reads one byte per 4 KiB page of the whole table, once, and records `prefetch_s`. The design prefetches at load; the test does the same.
- **The host thread.** One thread, on its own core, raised with `SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL)` under `#ifdef _WIN32` and left alone elsewhere. No other priority or affinity call, and no process-wide setting. It spins on `req_seq`. For each request it reads the 8 ids, gathers 128 rows of 72 B at offsets `mix64(id, seq, row) % (table_bytes - 72)`, so they spread over the whole table as the engine's hashed rows do (`csrc/ple_table_iq.hpp:208-232`), folds them into a checksum it keeps, and then calls `mbox_serve`. It times each gather. It stops when an atomic `stop` flag is set; the check sets the flag, joins the thread, and only then unmaps. Page faults over the soak come from `K32GetProcessMemoryInfo` (kernel32; no extra library) or `getrusage` elsewhere.
- **The device side.** `k_amd_tape_mbox`: a kernel of its own in this header, with R1b's task loop and three special tasks. `k_amd_tape_step` is not edited. Grid: `occ_grid(x, <kernel>, 256)` workgroups of 256 threads (Task 34a: `occ * x.cus` from the occupancy query; fails with `no occupancy`). `occ` and `workgroups` go into `metrics`.
  - Task 0 of stage 0 calls `mbox_post`, and stores `wall_clock64()` as `t_post`.
  - Task 0 of stage 1 is the only poller. Thread 0 calls `mbox_wait` at system scope with the launch's sequence number and R1b's `stall_ticks`. Then all 256 threads of that workgroup copy the reply: thread `t` loads words `t`, `t + 256`, ... of `reply` (9 words each) with `DeviceSysAtomics::load_relaxed`, compares each with `mbox_word`, adds mismatches to `mbox_bad` with a device-scope atomic add, and stores the word to a device buffer that has the same address in every launch. Thread 0 then stores `t_copied` and publishes the stage. `wait_ticks` is `mbox_wait`'s own; `turn_ticks` is `t_copied - t_post`.
  - Every task of stages 2 to 13 (192 tasks of R1b's 16 per stage, taken by whichever workgroups claim them) reads that device copy with device-scope atomic loads, folds it, and compares the fold with the fold of `mbox_word` for this launch's sequence number. A mismatch adds 1 to `copy_bad` with a device-scope atomic add. The reply changes with every launch and the address does not: this is the stale-read case.
  - The reply is checked, not mixed into the stage data, so `r1b_expected_checksum` still applies to every stage.
- One request is outstanding at a time. The first abort ends the soak: `aborts` is 1, `pass` is false, and `note` names the launch. So no sequence is ever re-used after an abort.
- The `Mailbox` lives in mapped host memory; if that allocation or the table mapping fails the check fails with the reason in `note`.
- **What is judged.** Layer 0 covers about 110 us of a real round. `late_us = max(0, turn_us - 110)` per launch: how long the tape would have stood still. `meets_100us` is `late_us_p99 <= 100 && late_us_p999 <= 120`.
- `metrics`: `steps`, `aborts`, `resets`, `checksum_errors`, `wall_clock_khz`, `step_ms` (median, p99, max), `meets_50ms` (max step at most 50 ms; a record, not part of `pass`), `mbox_bad`, `copy_bad`, `wait_us`, `turn_us`, `late_us` (median, `_p99`, `_p999`, `_max` of each), `gather_us` (median, `_p99`, `_p999`), `page_faults`, `launches`, `table_kind` (`file` or `anon`), `table_mib`, `hold_mib`, `prefetch_s`, `meets_100us`, `occ`, `workgroups`.
- Pass: `steps > 0`, zero aborts, zero resets, zero checksum errors, the same checksums at every workgroup count, `mbox_bad == 0`, `copy_bad == 0`, no launch over 250 ms. R1b's 50 ms step term is not in it. The check fails with a note when the clock rate is missing, as R1b does.
- One comment line each states what keeps the device from reading a stale `rep_seq` and a stale copy.

- [ ] **Step 1: Write the failing test** in `test_selftest_cli.sh`: `--check r1m --minutes 0` exits 2 with the existing `--minutes` message; `--check r1m --minutes 1 --table /nonexistent` with no device prints a refused line and does not create the file; the `r1m` line no longer contains `not built`. In review, confirm the pass expression has no time in it but the 250 ms limit.
- [ ] **Step 2: Commit and push** `git commit -m "Add failing R1m CLI test"`. Verify (CI): `hip-selftest` red.
- [ ] **Step 3: Implement** the header.
- [ ] **Step 4: Commit and push** `git commit -m "Add persistent-kernel mailbox check R1m on a host table"`. Verify (CI): all jobs green on the Linux and the Windows build; `k_amd_tape_mbox` has zero scratch.

### Task 33: Home runs `tree-log` and `experiments` (local, then home)

Built. Two later tasks change it: Task 30a moves the `n4` verdict to `meets_15pct`, and Task 45 adds `--table` to the `r1m` step and lets `_caps` run without an engine. The text below is as built.

**Files:**
- Modify: `tools/amd/run.py`, `docs/amd/HOME_RUNS.md`
- Test: `tests/test_amd_run_subcommands.py`

**Interfaces:**
- Consumes: `tree_oracle.analyse_dir`; `trace.compare`, `trace.read_trace`, `trace.round_stats`, `trace.read_snapshot_header`; `Run`, `_launch`, `_engine`, `_engine_files`, `_engine_args`, `_tool`, `_tokenize`, `_checks`, `_grep`, `_suite`; the flags, the `AMD_CAPS` line and the prefill head rows of Tasks 27 to 29; the checks of Tasks 30 to 32 and the selftest's `--list`.
- Produces, registered in `SUBCOMMANDS`. `ENGINE` is as in the Phase 0-1 plan. `--quick` applies to both.

| Subcommand | Steps | `results` and pass rule |
|---|---|---|
| `tree-log` | `caps` (below; engine token `trace-tree`). `code`: `eval_accuracy --suite humaneval --configs CUSTOM --mode dflash2 --bin <engine> --tokenizer <dir> --out-prefix <run>/code`, called as `_accuracy` calls it (`tools/amd/run.py:447-453`), with engine args `--max-seq 65536 --trace-tree <run>/tree_code` (`--he-limit 20` with `--quick`). `chat`: `ENGINE --max-seq 65536 --max-new 1024 --mode both --trace-tree <run>/tree_chat` on the suite's 4 `prose` prompts, with the tokenizer's stop ids as `r9` passes them. Then `oracle_code` and `oracle_chat`: `tree_oracle.analyse_dir` | `code` and `chat`: the analyser's result with its source; `humaneval_solved`; `parity`: `{"lines", "expected": 4, "pass", "source"}` as `gate-a` builds it (`tools/amd/run.py:411-415`); `verdict` is the code verdict. Failed when `caps` fails, a step exits non-zero, a `tree.jsonl` is missing or empty, the analyser raises, or the chat log does not hold exactly 4 `[PARITY]` lines, all `0-DIFF PASS`. A `drop` or `no_data` verdict is not a failure |
| `experiments` | `caps` (below; engine tokens `trace-router pf-elide-last pf-head`, selftest checks `r5n r11c r12 r1m`). `selftest`: `--check r0,r5n,r11c,r12`. N5 (`n5_ref`, `n5_elide`, `n5_compare`): one prompt of about 10K tokens (as `gate-a` builds it), run twice with `ENGINE --max-seq 65536 --mode nospec --max-new 8 --pf-chunk 2048 --trace <d> --snap-save <f> --snap-at 1`, the second with `--pf-elide-last`; then `trace.compare(..., exact=True)`, the two snapshots' section hashes, and the first-token rows. N1 (`router`): `ENGINE --max-seq 65536 --max-new 128 --mode dflash2 --trace <d> --trace-u --trace-router` on the 16 suite prompts, then `round_stats`. Last, `selftest_r1m`: `--check r1m --minutes 30` (2 with `--quick`) | `checks` (one entry per check); `n5`: `{"equal", "first_diff", "snapshot_equal", "first_token_equal"}`; `router`: `{"recall", "per_layer", "rounds"}`; `verdicts` and `errors` per experiment (rules below); `failed_step` is the first failure |

- **`caps` step, first in both subcommands, before anything that loads a model or soaks.** `_caps(run, cfg, engine_tokens, check_names)`:
  - `caps_engine`: `run.step` of `_launch(cfg["engine_exe"]) + ["--caps"]` with a 60 s timeout and nothing else on the command line (no model, so an old engine stops on its default model path within the timeout). The tokens are read from the log's `AMD_CAPS` line with `_grep`. Its exit status is not checked (an old engine exits 1); a timeout fails the run at `caps_engine`.
  - `caps_selftest`, only when `check_names` is not empty: `run.step` of the selftest with `--list`, 60 s; the names are its one output line split on spaces.
  - Then `run.call("caps", ...)` raises `RuntimeError` when a token or a name is missing, with the message `engine_exe predates this addendum: no trace-tree` or `selftest_exe predates this addendum: no r12 r1m` (every missing item named; both binaries named when both are short). `Run.__exit__` records it, so `summary.json` has `status: failed`, `failed_step: caps` and that `error`, and no later step has started. A missing `AMD_CAPS` line means every engine token is missing.
- **`experiments` order and stop rule.** After `caps`, `selftest`. When its log has no R0 line or R0's `pass` is not true, the run ends there with `failed_step: r0`, exactly as `risk` does (`tools/amd/run.py:320-321`), and no model is loaded. An old selftest never gets this far: `caps` has already failed it (it would exit 2 with `unknown check` before printing R0, `csrc/amd/selftest_amd.cpp:1251-1255`). After a passing R0 every experiment runs even if an earlier one failed.
- **`n5` fields.** `equal` and `first_diff` come from `trace.compare(ref, elided, True)`. `snapshot_equal`: the two snapshots have the same section names and the same hash per section (`trace.read_snapshot_header`). `first_token_equal`: in each trace take the last `prefill` record; both must carry `top64_logits` (Task 29), and `out_ids`, `top64_ids` and `top64_logits` must be equal. A trace whose last `prefill` record has no `top64_logits` is an error for N5 (`errors["n5"]` says `no first-token rows in <dir>/steps.jsonl`), not a `keep`: this is the spec's "first-token logits equal" and it must have been measured. The helper is private to `run.py`.
- **`router` fields.** `recall` is `round_stats(...)["router_recall"]`. `None` (no record carried `rr_hit`) is an error for N1 (`errors["router"]`), verdict `no_data`.
- **Verdicts.** Each is `keep`, `drop` or `no_data`. A missed target is `drop` with status `ok`. `no_data` means the measurement is missing or its check did not pass, and the run is failed for that reason.

| Verdict | `keep` when | `drop` when | `no_data` when |
|---|---|---|---|
| `n5` | `equal`, `snapshot_equal` and `first_token_equal` are all true | any of the three is false | an N5 step failed or the first-token rows are missing |
| `n1_expert` | `router.recall >= 0.80` | below 0.80 | the step failed or `recall` is `None` |
| `n1_tape` | `r12` passed and `meets_25pct` | `r12` passed, `meets_25pct` false | `r12` line missing or `pass` false |
| `n2` | `r1m` passed and `meets_100us` | `r1m` passed, `meets_100us` false | `r1m` line missing or `pass` false |
| `n4` | `r5n` passed and `meets_1p6x` | `r5n` passed, `meets_1p6x` false | `r5n` line missing or `pass` false |
| `n8` | `r11c` passed and `within_rate` | `r11c` passed, `within_rate` false | `r11c` line missing or `pass` false |

- **`experiments` fails** when `caps` fails, R0 does not pass, a check line is missing, a check reports `pass: false` (a wrong value, an abort or a reset), or an experiment's step exits non-zero or raises. It does not fail on any `drop`.
- **Expected round counts** (estimates for sizing, not results). `chat`: 4 prompts of up to 1,024 new tokens in `dflash2` mode (no lookup rounds), all four scored by the two folds. At 1.8 to 2.5 accepted tokens per round (R9's chat thresholds are 1.8 and 2.2) that is about 1,600 to 2,300 scored rounds when the answers run to the cap, and `MIN_ROUNDS` (500) is reached once the four answers total about 1,250 tokens. `code`: 164 problems, all scored; thousands of rounds. With `--quick` (20 problems) `code` may stay under 500 and report `no_data`, which is the right quick result. `rounds` is in each result, so a short run is visible.

- Required config keys: `tree-log` needs `ENGINE_KEYS + ["tokenizer_dir"]`; `experiments` needs those and `selftest_exe`.
- `docs/amd/HOME_RUNS.md`: under "Get the Windows build", one line that steps 8 and 9 need an artifact built after this addendum. Under "Steps, in order":
  - `8. python -m tools.amd.run experiments --config home.json`. Checks first that the build has the new flags and checks. Then new risk checks, the prefill equality test and router recall, then a 30-minute mailbox soak. Use the desktop normally during the soak. `--quick` shortens it to 2 minutes.
  - `9. python -m tools.amd.run tree-log --config home.json`. Logs every speculative tree on HumanEval and the chat prompts, then scores them offline.

- [ ] **Step 1: Write the failing tests** (engine and selftest doubles as in the file; the engine double prints the `AMD_CAPS` line for `--caps` and writes a fixture `tree.jsonl` when it sees `--trace-tree`; the selftest double answers `--list`; each double takes the tokens or names to leave out)

```python
class TreeLog(EngineBase):
    def test_tree_log_reports_both_sets(self):          # status ok; results["code"]["verdict"] present; humaneval_solved read; chat argv has ["--max-new", "1024"]
    def test_tree_log_drop_is_not_a_failure(self):      # verdict "drop", status ok
    def test_tree_log_no_data_is_not_a_failure(self):   # chat fixture of 3 rounds -> chat verdict "no_data", status ok
    def test_tree_log_old_engine_fails_at_caps(self):   # double prints no AMD_CAPS line -> failed_step "caps", error has "engine_exe" and "trace-tree"; no "code" step in steps
    def test_tree_log_missing_tree_file_fails_at_code(self):   # caps ok, double writes no tree.jsonl -> failed_step "code"
    def test_tree_log_replay_error_fails_oracle(self):  # corrupt fixture -> failed_step "oracle_code"
    def test_tree_log_chat_parity_diff_fails(self):
    def test_tree_log_three_parity_lines_fail(self):    # 3 lines, all 0-DIFF PASS -> failed_step "chat"
    def test_tree_log_quick_limits_humaneval(self):     # argv has ["--he-limit", "20"]
    def test_tree_log_eval_output_stays_in_run_dir(self):   # argv has "--out-prefix" followed by a path under the run directory
class Experiments(EngineBase):
    def test_experiments_records_checks_and_verdicts(self):      # all six verdicts "keep"
    def test_experiments_old_selftest_fails_at_caps(self):       # --list lacks r12 and r1m -> failed_step "caps", error has "selftest_exe", "r12", "r1m"; no "selftest" step
    def test_experiments_old_engine_fails_at_caps(self):         # AMD_CAPS lacks pf-head -> failed_step "caps", error has "pf-head"; no "n5_ref" step
    def test_experiments_stops_without_r0(self):                 # caps ok, no R0 line -> failed_step "r0"; no "n5_ref" step
    def test_experiments_r0_false_stops(self):                   # R0 pass false -> failed_step "r0"
    def test_experiments_n5_mismatch_is_a_drop(self):   # status ok, verdicts["n5"] == "drop"
    def test_experiments_n5_first_token_diff_is_a_drop(self):    # hashes and snapshots equal, last prefill top64_logits differ -> first_token_equal False, "drop", status ok
    def test_experiments_n5_without_head_rows_is_an_error(self): # last prefill record has no top64_logits -> errors["n5"], verdict "no_data", status failed
    def test_experiments_router_below_80_is_a_drop(self):
    def test_experiments_router_fields_missing_is_no_data(self): # no rr_hit -> errors["router"], verdicts["n1_expert"] == "no_data"
    def test_experiments_missed_targets_are_drops(self):         # meets_25pct, meets_100us, meets_1p6x, within_rate all false, every pass true -> four "drop", status ok, failed_step None
    def test_experiments_continues_after_one_crash(self):   # router step exits 3 -> errors["router"] set, r1m still ran, failed_step "router"
    def test_experiments_quick_runs_r1m_two_minutes(self):
    def test_experiments_check_false_fails(self):       # r12 pass false -> failed_step "selftest", verdicts["n1_tape"] == "no_data"
```

- [ ] **Step 2: Run** `python -m unittest tests.test_amd_run_subcommands -v` (local). Expected: FAIL, unknown subcommands.
- [ ] **Step 3: Implement** the two subcommands and the `HOME_RUNS.md` lines.
- [ ] **Step 4: Run** `python -m unittest discover -s tests -v` (local). Expected: all OK.
- [ ] **Step 5: Commit and push** `git commit -m "Add tree-log and experiments home runs"`. Verify (CI): `python` green.
- [ ] **Step 6 (home, with the artifact of the last green run):** `experiments`, then `tree-log`. Expected: both directories have `summary.json` with a verdict per technique.

### Task 34: Check registry, one header per new check (CI)

This task runs first. It makes Tasks 31, 32 and 36 to 42 file-disjoint, so they can be built side by side.

**Files:**
- Modify: `csrc/amd/selftest_amd.cpp`
- Create: `csrc/amd/checks_r12.hpp`, `checks_r1m.hpp`, `checks_dot2.hpp`, `checks_cgemm.hpp`, `checks_coissue.hpp`, `checks_handoff.hpp`, `checks_stream.hpp`, `checks_probe.hpp`, `checks_paging.hpp` (stubs)
- Test: `tests/amd/test_selftest_cli.sh`

**Interfaces:**
- The `NAMES` array and the `if` chain of the dispatch (`csrc/amd/selftest_amd.cpp`, `NAMES` and `r = r5(x)` on `amd/p1b`) become one table of name, function and a `needs_flag` bit. `--list` prints the table's names in order. `--check` looks a name up in it. Behaviour of the built checks does not change.
- Each new header is included once, after the helpers (`DMem`, `timed`, `med3`, `fill`, `download`, `pat`, `Fail`, `HIPCK`, `Res`), and defines one function per check. A stub returns `pass: false` with `note: "not built"`.
- The table order is the `--list` line of "Shared formats".
- `paging` has `needs_flag` set: without `--allow-overcommit` it prints a refused line with `note: "needs --allow-overcommit"` and allocates nothing.
- Every new option is parsed here, into the context the checks receive, so no later task edits the argument loop: `--allow-overcommit`, `--table FILE`, `--table-mib M` (default 1024, at least 64), `--paging-from-mib` (default 19456) and `--paging-to-mib` (default 24064; both at least 1024, from below to). A bad value exits 2 with the option named, as `--minutes` does.
- With no device every check prints one refused line, as today.

- [ ] **Step 1: Write the failing test** in `test_selftest_cli.sh`: `--list` prints the full line; a loop over `r1m` and every name after `r11c` runs `--check r0,<name>` with no device and expects two lines, the second refused; `--check paging` without the flag prints the `needs --allow-overcommit` note; an unknown name still exits 2 with `unknown check`; `--paging-from-mib 0` and `--table-mib 1` exit 2.
- [ ] **Step 2: Commit and push** `git commit -m "Add failing check registry test"`. Verify (CI): `hip-selftest` red.
- [ ] **Step 3: Implement** the table and the nine stubs.
- [ ] **Step 4: Commit and push** `git commit -m "Make the selftest check list a table with one header per check"`. Verify (CI): all jobs green; the spill report lists the same kernels as before.

### Task 34a (fix): registry changes for revision 3 (CI)

Task 34 is built on `amd/p1b-t34`. This is a fix on that code. It runs first; Tasks 30a, 31, 32, 36, 37, 39 to 42 and 46 start from it.

**Files:**
- Modify: `csrc/amd/selftest_amd.cpp`, `tests/amd/test_selftest_cli.sh`
- Delete: `csrc/amd/checks_coissue.hpp`
- Create: `csrc/amd/checks_primeq.hpp` (stub)

**Interfaces:**
- The table loses `coissue` and gains `primeq` in the same place. `--list` prints `r0 r1 r1b r1m r2 r3a r3b r4 r5 r5n r11 r11c r12 dot2 cgemm primeq handoff ntload phase iu4ord hwid paging`. The `primeq` stub returns `pass: false` with `note: "not built"`.
- The dispatch order of the addendum stays and stays tested: `needs_flag` first; then a stub prints `not built` even with no device; then a failed or missing R0 refuses.
- New option `--hold-mib H` (default 0, 0 to 65536), parsed into the context. A bad value exits 2 with the option named.
- `--table` together with `--table-mib` exits 2 with `use --table or --table-mib, not both`.
- New helper beside `timed`: `template <class K> int occ_grid(Ctx& x, K kernel, int block)`. It calls `hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel, block, 0)`, throws `Fail{"no occupancy"}` when `occ < 1`, and returns `occ * x.cus`. It also stores `occ` in the context so a check can print it. R1b keeps its own call.
- Nothing else in the built checks changes.

- [ ] **Step 1: Write the failing test** in `test_selftest_cli.sh`: the new `--list` line; the stub loop covers `primeq` and no longer `coissue`; `--check coissue` exits 2 with `unknown check`; `--hold-mib -1` exits 2; `--table a --table-mib 64` exits 2.
- [ ] **Step 2: Commit and push** `git commit -m "Add failing registry tests for revision 3"`. Verify (CI): `hip-selftest` red.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Commit and push** `git commit -m "Replace the co-issue check with primeq and add the occupancy grid helper"`. Verify (CI): all jobs green.

### Task 35: IQ3_XXS integer forms and the FP16 exactness test (CI)

Spec: rule K1 and collector C23, host part. This is the host comparison of integer-coded against scaled-FP16 weights.

**Files:**
- Modify: `csrc/amd/arith_host.hpp`
- Create: `tests/amd/test_iq3_exact.cpp`

**Interfaces:**
- Consumes: `q4iq::h_iq3xxs_grid` and the sign table from `csrc/ggml_iq_tables_host.hpp`; the layout of `block_iq3_xxs` (98 B per 256 weights: FP16 `d`, 64 index bytes, 8 words of 28 sign bits and a 4-bit scale), as `csrc/ggml_iq_common.cuh:503-516` reads it.
- Produces, in `q4amd`:
  - `Q4AMD_FN void iq3_unpack(const uint8_t* blk98, int8_t m[256], uint8_t s2p1[8], uint16_t* d_bits)`: `m[i]` is the grid value with its sign (size at most 62); `s2p1[b]` is `2s + 1` for sub-block b (1 to 31); `d_bits` is the raw FP16 scale.
  - `Q4AMD_FN float f16_round(float v)` (round to nearest even through IEEE half, infinity on overflow), `Q4AMD_FN bool f16_exact(float v)`, `Q4AMD_FN float f16_from_bits(uint16_t)`.
  - `Q4AMD_FN double iq3_dot_f64(const uint8_t* blk98, const float* x256)`: the GGUF dequant `d * (0.5 + s) * 0.5 * m` in float64, summed in float64. The reference.
  - `Q4AMD_FN float iq3_dot_int8(const uint8_t* blk98, const int8_t* xq256, const float* xs8)`: rule K1's decode form. Per sub-block of 32: the int32 sum of `m * xq`, then `acc = fmaf((float)sum, dw * xs[b], acc)` with `dw = d * (0.5f + s) * 0.5f`, sub-blocks in order. This is the reference's arithmetic.
  - `Q4AMD_FN float iq3_dot_folded(const uint8_t* blk98, const float* xh256)`: rule K1's prefill form. Operand `(float)(s2p1[b] * m[i])`; an FP32 sum over the 256 columns in column order; then one multiply by `d * 0.25f`.
  - `Q4AMD_FN float iq3_dot_scaled_f16(const uint8_t* blk98, const float* xh256)`: the form rule K1 forbids. Each weight is `f16_round(d * (0.5f + s) * 0.5f * m)`; an FP32 sum in column order.
  - `Q4AMD_FN float dot2acc_single(float acc, float a0, float b0, float a1, float b1)` (one rounding of `a0*b0 + a1*b1 + acc`, computed in float64) and `dot2acc_split` (each product and each add rounded to FP32). Task 36 reports which one the card matches.

- [ ] **Step 1: Write the failing test** `tests/amd/test_iq3_exact.cpp`:

```cpp
// every operand: for s in 0..15, each grid magnitude g in {4,12,...,52,62}, both signs: f16_exact((2s+1) * g) and |(2s+1) * g| <= 1922
// BF16 cannot hold it: 31 * 62 needs more than 8 significant bits (CHECK on the bit pattern); every g alone does fit
// sub-block bound: 32 * 62 * 127 < 2^24, so iq3_dot_int8's integer sum is exact in FP32 too
// iq3_unpack on 10,000 random blocks: d * (0.5 + s) * 0.5 * m equals the float32 dequant by ggml_iq_common's rule
// iq3_dot_int8: each sub-block sum equals a 64-bit integer sum, and is the same taken in 4 different orders
// folded with integer-valued x (|x| <= 15): equals the exact integer sum times d/4, in any column order (sum < 2^24)
// scaled FP16 weights: over every finite FP16 d and every (s, g), count weights where f16_round(w) != w;
//   print rounded_share and max_rel_err; CHECK(rounded_share > 0)
// 10,000 random blocks, random FP16-exact x: mean |iq3_dot_folded - f64| <= mean |iq3_dot_scaled_f16 - f64|; print both
// dot2acc_single and dot2acc_split agree on integer inputs under 2^24 and differ on a hand-picked FP case
```

- [ ] **Step 2: Commit and push** `git commit -m "Add failing IQ3_XXS integer-operand tests"`. Verify (CI): `host-cpp` red on the missing functions.
- [ ] **Step 3: Implement** the functions.
- [ ] **Step 4: Commit and push** `git commit -m "Add IQ3_XXS integer forms and the FP16 exactness test"`. Verify (CI): `host-cpp` green on g++ and cl. The printed share and error are arithmetic facts, not performance, and go into the Phase 2 plan.

### Task 35a (fix): IQ3_XXS row forms and the pre-signed table entry (CI)

Task 35 is built on `amd/p1b-t35`: its IQ3 functions sit behind `Q4AMD_WITH_IQ3_TABLES`, and `dot2acc_split` is `(acc + a0*b0) + a1*b1`. Both stay. Revision 2 left the K = 2,048 reduction order to each check. This fix puts it in one place.

**Files:**
- Modify: `csrc/amd/arith_host.hpp`, `tests/amd/test_iq3_exact.cpp`

**Interfaces** (in `q4amd`, behind `Q4AMD_WITH_IQ3_TABLES`):
- `Q4AMD_FN float iq3_row_int8(const uint8_t* blks, int nblk, const int8_t* xq, const float* xs)`: rule K1's int8 form over a row of `nblk` blocks of 98 B. `xq` has `nblk * 256` values, `xs` one scale per 32 of them. One chain: `acc = 0`; for block `k` ascending and sub-block `j` in 0..7: `sumi` is the int32 sum of `m[i] * xq[i]` over the 32 weights; `dw = f16_from_bits(d_bits) * (0.5f + s) * 0.5f` with `s = (s2p1[j] - 1) / 2`; `acc = fmaf((float)sumi, dw * xs[k * 8 + j], acc)`. Returns `acc`.
- `Q4AMD_FN float iq3_row_folded(const uint8_t* blks, int nblk, const float* xh)`: the FP16-activation form. For block `k` ascending: `S` is the FP32 sum, in column order, of `(float)(s2p1[b] * m[i]) * xh[i]` over its 256 columns; `acc = fmaf(S, f16_from_bits(d_bits) * 0.25f, acc)`.
- `Q4AMD_FN void iq3_presigned(uint8_t grid_index, uint8_t sign4, int8_t out[4])`: the four grid magnitudes of `h_iq3xxs_grid[grid_index]`, weight `l` negated when bit `l` of `sign4` is set. This is one entry of the 16 KiB table of Task 36.

- [ ] **Step 1: Write the failing tests** in `test_iq3_exact.cpp`: with `nblk = 1`, `iq3_row_int8` equals `iq3_dot_int8` and `iq3_row_folded` equals `iq3_dot_folded`, bit for bit, on 10,000 random blocks; with `nblk = 8` and integer-valued `xh` of size at most 15, `iq3_row_folded` is the same with the columns of each block summed in reverse; for all 256 x 16 `(grid_index, sign4)`, `iq3_presigned` equals the grid bytes with those signs, and every value is in -62..62.
- [ ] **Step 2: Commit and push** `git commit -m "Add failing IQ3_XXS row form tests"`. Verify (CI): `host-cpp` red.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Commit and push** `git commit -m "Add IQ3_XXS row forms and the pre-signed table entry"`. Verify (CI): `host-cpp` green on g++ and cl.

### Task 36: Selftest check `dot2`, the few-column expert kernel, and the probe report (CI, then home)

Spec: technique 16, collector C19. The check keeps the name `dot2`; it now times `sudot4` first.

**Files:**
- Modify: `csrc/amd/checks_dot2.hpp` (replaces the stub)
- Create: `tools/amd/probe_report.py`, `tests/test_amd_probe_report.py`
- Modify: `.github/workflows/amd.yml` (`hip-selftest` and `hip-windows`)

**Interfaces:**
- Consumes: `iq3_unpack`, `iq3_row_int8`, `iq3_presigned`, `dot2acc_single`, `dot2acc_split` (Tasks 35, 35a). The header defines `Q4AMD_WITH_IQ3_TABLES` before it includes `arith_host.hpp`.
- **Data.** One 256 MiB slab of IQ3_XXS blocks, read as a matrix with K = 2,048: 8 blocks, 784 B, per row; 342,392 rows. Every byte is `mix32` of its index, so the index bytes are random and the grid lookups are not in a pattern. Then the first two bytes of each block are overwritten with the FP16 bits of `(1 + (mix32(block) & 255) / 256) * 2^-6`, so every `d` is finite and positive. Activations: 8 columns of 2,048 int8 in -127..127 from `mix32`, and one FP32 scale per 32 of them, `(0.5 + (mix32 & 1023) / 1024) * 2^-7`.
- Grid: `occ_grid(x, <kernel>, 256)` workgroups of 256 threads (Task 34a: `occ * x.cus` from the occupancy query; fails with `no occupancy`). `occ` and `workgroups` go into `metrics`. Thread `t` of workgroup `w` takes rows `w * 256 + t`, then every `workgroups * 256`-th row after it.
- **Kernels**, each a template on the column count C. Each row and column gives `iq3_row_int8`'s value: one chain over the 64 sub-blocks, `acc = fmaf((float)sumi, dw * xs, acc)`, written with `fmaf` so nothing depends on contraction.
  - `k_amd_fc_sudot4<C>`, C = 1, 2, 4, 8: each sub-block's 32 weights are decoded into 8 packed words of four signed int8 in registers (grid word from the 1 KiB grid, signs applied in registers); `sumi` is 8 `__builtin_amdgcn_sudot4(true, w, true, x, sumi, false)` per column.
  - `k_amd_fc_lut<C>`, C = 1, 2, 4, 8 (Carbon #4): the same, but each word of four signed weights is one read from a 16 KiB LDS table indexed by `(grid byte, 4 sign bits)`, which the workgroup fills from `iq3_presigned` at its start.
  - `k_amd_fc_dot2<C>`, C = 1, 2, 4, 8: weights and activations converted to `_Float16`; `sumi` is a chain of 16 `__builtin_amdgcn_fdot2` per column as an FP32 value, with two columns' chains written side by side in the loop body and no data dependence between them. Builtin probe: the kernel is declared always; inside its body `#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(<builtin>)` uses the builtin and stores 1 to an output word, `#else` stores 0; the host reads the word. Nothing is behind `__has_builtin` at file scope. The word gives `has_fdot2`. Without the builtin the kernel writes zeros and is not timed.
  - `k_amd_fc_iu8<C>`, C = 4, 8: the same decode, products on IU8 WMMA tiles with C live columns of 16, signed by signed.
- An untimed launch of `k_amd_fc_dot2<1>` on non-integer FP16 inputs is compared with the two host models and gives `round_model`: `single`, `split` or `other`.
- Rates are useful T MAC/s: `rows * 2048 * C / time / 1e12`, `med3` of the launch over the whole slab. A launch is about 13 ms at 20 GB/s.
- `metrics`: `has_fdot2`; `tmacs_sudot4_c1/c2/c4/c8`, `tmacs_lut_c1/c2/c4/c8`, `tmacs_dot2_c1/c2/c4/c8`, `tmacs_iu8_c4/c8`; `gbps_sudot4_c4`, `gbps_lut_c4`, `gbps_dot2_c4`; `dot2_ints_equal` (the dot2 kernel's first 2,048 rows equal the host bit for bit); `round_model`; `best_c4` (the name of the fastest of `sudot4`, `lut`, `iu8`, and `dot2` only when `dot2_ints_equal`); `tmacs_best_c4`; `meets_6p4` (`tmacs_best_c4 >= 6.4`); `lut_beats_reg` (`tmacs_lut_c4 >= 1.10 * tmacs_sudot4_c4`); `dot2_beats_sudot4` (`has_fdot2 && dot2_ints_equal && tmacs_dot2_c4 >= 1.15 * max(tmacs_sudot4_c4, tmacs_lut_c4)`).
- Why 6.4: 4 columns over a 98 B block are 10.45 MAC per byte, so 858 GB/s allows 8.97 T MAC/s. Peak needs 5.5 T MAC/s useful with 3.46 live columns of 4, which is 6.4. Revision 2's 10.5 was above the byte bound.
- Pass: the first 2,048 rows of every `sudot4`, `lut` and `iu8` kernel equal `iq3_row_int8` on the host, bit for bit; the dot2 kernels are within `1e-4 * max(|host|, 1e-6)`; no launch over 250 ms. No rate in the pass expression.
- `tools/amd/probe_report.py`: `report(disasm_text, source) -> dict` and a CLI `python -m tools.amd.probe_report DISASM --source linux|windows --out probes.json`, producing the "Probe file" format. It covers every kernel that format names, whichever task builds it.
- Workflow. `hip-selftest`: after the tape disassembly step, disassemble the whole object with the same `llvm-objdump` flags, run the CLI with `--source linux`, upload `probes.json` as its own artifact `probes`. `hip-windows` gains `needs: hip-selftest`, downloads that artifact into `build/amd`, and, when `llvm-objdump.exe` is beside the SDK's clang, builds a device-only object of `selftest_amd.cpp` with the job's own flags and overwrites the file with `--source windows`. Neither step fails on a count of zero. `scripts/amd/build_home.ps1` is not changed: a home-built tree has no `probes.json`, and Task 45 says what that means.

- [ ] **Step 1: Write the failing tests.** `tests/test_amd_probe_report.py`, on a fixture disassembly in the test:

```python
def test_counts_pairs_per_template_instance(self):     # k_amd_fc_dot2<4> and <8> counted apart
def test_pair_needs_both_halves_dot2acc(self):         # v_dual_dot2acc :: v_dual_mov counts in dual_dot2acc_one only
def test_absent_kernel_is_null(self):
def test_nt_bits_ignore_scalar_loads(self):            # s_load_dwordx2 first, then global_load_b128 ... slc -> ["slc"]
def test_nt_bits_empty_when_loads_carry_none(self):    # [] with nt_loads > 0
def test_handoff_inv_needs_gl1_then_gl0(self):
def test_cli_writes_source(self):
```

`test_selftest_cli.sh`: the `dot2` line no longer says `not built`.
- [ ] **Step 2: Run** `python -m unittest tests.test_amd_probe_report -v` (local). Expected: FAIL, module missing.
- [ ] **Step 3: Implement** the script, the header and the workflow steps.
- [ ] **Step 4: Commit and push** `git commit -m "Add the few-column expert kernel check and the probe report"`. Verify (CI): all jobs green; the kernels have zero scratch; `probes.json` is in both artifacts.

### Task 37: Selftest check `cgemm`, the compressed-operand IQ3_XXS GEMM (CI, then home)

Spec: rules K1 and K2, collector C21. Three forms are timed; the int8 form is the one the exact prefill floor is judged on.

**Files:**
- Modify: `csrc/amd/checks_cgemm.hpp` (replaces the stub)

**Interfaces:**
- Consumes: `iq3_unpack`, `iq3_row_int8`, `iq3_row_folded`, `iq3_dot_f64` (Tasks 35, 35a; define `Q4AMD_WITH_IQ3_TABLES` first); R5's WMMA operand layouts.
- **Shape.** One launch multiplies a window of R = 8,192 weight rows (K = 2,048; 8 blocks, 784 B, per row; 6.1 MiB) by T tokens: 1.07 G MAC at T = 64. That is 29 ms at 37 T MAC/s and 107 ms at 10. Windows follow each other through a 64 MiB slab, so no window is read twice in a row. The slab is filled as in Task 36: `mix32` bytes, then a finite positive `d` per block.
- **Work unit:** 16 rows by 16 tokens by K. One wave computes one unit as 128 WMMA steps of K = 16. A workgroup's 8 waves take 8 neighbouring row tiles for one token tile. The grid is `(R / 16) * (T / 16) / 8` workgroups of 256 threads; it may exceed the resident count, since nothing here waits on another workgroup.
- **Activations** are gathered through a token index list (a fixed shuffle of 0..T-1) into LDS, one K-slice of 256 columns at a time for the 16 tokens of the unit: 4 KiB as int8, 8 KiB as FP16. Scales for the int8 form (one per token and 32 columns) go beside them.
- **Three forms:**
  - `k_amd_cgemm_i8` (rule K1's default): weights decoded into registers as signed int8, activations int8 (Q8_1), IU8 WMMA signed by signed. After every 32 columns (two steps): `acc = fmaf((float)sumi, dw * xs, acc)` per row and token, sub-blocks ascending. This is `iq3_row_int8`.
  - `k_amd_cgemm_f16` (the arm): weights decoded into registers as the folded FP16 operands `(2s+1) * m`, activations FP16, FP16 WMMA with an FP32 accumulator. After every 256 columns: `acc = fmaf(S, d * 0.25f, acc)`, blocks ascending. This is `iq3_row_folded`.
  - `k_amd_cgemm_ring` (Carbon #6): `k_amd_cgemm_ring_decode` writes the folded FP16 operands of a 4,096-row window to a 16 MiB device buffer that is reused by every launch; `k_amd_cgemm_ring_mm` runs the FP16 WMMA of the form above from that buffer. Its time is the two launches together, over 4,096 rows.
- Nothing expanded is written to memory in the first two forms. LDS is at most 28 KiB. Zero scratch is required. The VGPR count is printed by CI and is not a requirement: one FP16 tile alone holds 24.
- **Data.** Timed and checked: integer-valued activations, int8 in -127..127 for the int8 form and FP16 integers of size at most 15 for the FP16 forms, so every 256-column sum is under 2^24. Untimed: random FP16 activations through `k_amd_cgemm_f16`, compared with `iq3_dot_f64` summed per row.
- **Rates.** Sustained rate: launches back to back for 3 s, each sized to at most 100 ms; the median of the launches that end in the last second. TFLOPS is 2 x MAC. Runs: int8 at T = 64 and at T = 16; f16 at T = 64; ring at T = 64.
- `metrics`: `tflops_i8_t64`, `tflops_i8_t16`, `tflops_f16_t64`, `tflops_ring_t64`, `tflops_cgemm` (equal to `tflops_i8_t64`), `tmacs_cgemm` (half of it), `meets_79tflops` (`tflops_cgemm >= 78.7`), `meets_74tflops` (`>= 74.3`), `meets_68tflops` (`>= 68`), `nongemm_budget_pct` (`max(0, 100 * (1 - 66.86 / tflops_cgemm))`: the share of prefill time the rest may take at the floor), `meets_f16_1p10` (`tflops_f16_t64 >= 1.10 * tflops_i8_t64`), `meets_ring_1p10` (`tflops_ring_t64 >= 1.10 * tflops_f16_t64`), `f16_ints_equal` and `ring_ints_equal` (the first 2,048 outputs equal `iq3_row_folded` bit for bit), `card_rel_err_max` and `card_rel_err_mean` (the untimed run against float64, each error divided by `max(|ref|, 1e-6)`), `lds_kib`.
- Why these lines: the floor is 33.43 T MAC/s blended, 66.86 TFLOPS. With 15% of the time outside GEMMs the GEMMs need 78.7; with 10%, 74.3. Revision 2's 75 met the floor only at 10%.
- Pass: the first 2,048 outputs of the int8 form at both T equal `iq3_row_int8` on the host, bit for bit; the FP16 forms are within `1e-4 * max(|host|, 1e-6)` of `iq3_row_folded`; no launch over 250 ms. No rate in the pass expression.

- [ ] **Step 1: Write the failing test**: the `cgemm` line no longer says `not built`.
- [ ] **Step 2: Commit and push** `git commit -m "Add failing compressed-operand GEMM test"`. Verify (CI): `hip-selftest` red.
- [ ] **Step 3: Implement** the header.
- [ ] **Step 4: Commit and push** `git commit -m "Add the compressed-operand IQ3_XXS GEMM rate check"`. Verify (CI): all jobs green; every `k_amd_cgemm_*` kernel has zero scratch; the VGPR counts are in the report.

### Task 38: dropped

It was the check `coissue`, VALU beside WMMA (C24). WMMA runs on the SIMD's own vector datapath, so mixed waves share issue slots and cannot pass the WMMA peak. Neon and the spec agree. Task 34a removes the name and the stub.

### Task 39: Selftest check `handoff`, stale reads behind an acquire (CI, then home)

Spec: rule K7, collector C22.

**Files:**
- Modify: `csrc/amd/checks_handoff.hpp` (replaces the stub)

**Interfaces:**
- Consumes: `DeviceAtomics`, the wait rule of `tape_wait` with R1b's `stall_ticks`.
- Grid: `occ_grid(x, <kernel>, 256)` workgroups of 256 threads (Task 34a: `occ * x.cus` from the occupancy query; fails with `no occupancy`). `occ` and `workgroups` go into `metrics`. `n` is rounded down to an even number. Pair `p` is writer `p` and reader `p + n / 2`, so a pair is far apart in the grid.
- Per pair: a ring of 256 blocks of 4 KiB (1,024 words), a `ready` counter and an `ack` counter, each counter on its own 256-byte line. Memory is `n / 2` MiB of rings; with less than that in free VRAM minus 1,024 MiB the check fails with `not enough free VRAM`.
- `k_amd_handoff(rings, ctl, mode, launch_no, out)` runs R = 256 rounds per launch. Round `r` is 1 to 256.
  - Writer: waits until `ack >= r - 1` (bounded wait, acquire). Its 256 threads fill the round's block, 4 words each, with `mix32(pair, launch_no, r, word)`. Thread 0 then stores `ready = r` with a device-scope release.
  - Reader: waits for `ready >= r` in the mode's way. Its 256 threads read the block, 4 words each, in the mode's way and count words that differ from this launch's and this round's value. The workgroup adds its count to `stale[mode]` with a device-scope atomic add, then thread 0 stores `ack = r` with a release.
  - The acknowledgement is what stops a writer from overwriting a block that is still being read.
- **Modes:**
  - 0, atomic: one block per pair, reused every round. The wait ends with an acquire. Every word is read with a device-scope atomic load.
  - 1, acquire then plain: the same block. The wait ends with an acquire. Words are read with plain loads. This is rule K7's form.
  - 2, no acquire, plain: the same block. The wait polls `ready` with relaxed device-scope loads and never does an acquire. Words are read with plain loads. This is the control: it should read stale words.
  - 3, fresh, no acquire, plain: round `r` uses block `r - 1` of the ring, so no block is read twice in one launch. Wait and loads as in mode 2. The next launch uses the same blocks with a new `launch_no`.
- Per mode: one untimed launch first, in which readers read their whole ring, then 407 timed launches (407 x 256 x 96 pairs is 10^7 hand-offs at 192 workgroups; the real count is printed). `us_handoff_<mode>` is the median launch time over 256.
- `metrics`: `handoffs`, `stale_atomic`, `stale_acq`, `stale_noacq`, `stale_fresh`, `us_handoff_atomic`, `us_handoff_acq`, `us_handoff_noacq`, `us_handoff_fresh`, `acq_clean` (`stale_acq == 0`), `sees_stale` (`stale_noacq > 0`), `fresh_clean` (`stale_fresh == 0`), `meets_acq_1p1x` (`us_handoff_atomic >= 1.10 * us_handoff_acq`), `fresh_beats_acq` (`fresh_clean && us_handoff_acq >= 1.15 * us_handoff_fresh`), `aborts`.
- Pass: `stale_atomic == 0`, zero aborts, no launch over 250 ms. Stale counts in modes 1 to 3 are results.
- A test that cannot see staleness must not give a keep. `sees_stale` is that guard: when the control reads no stale word, the pairs may share a WGP or the caches may never hold a block across rounds, and Task 45 gives `no_data`.

- [ ] **Step 1: Write the failing test**: the `handoff` line no longer says `not built`.
- [ ] **Step 2: Commit and push** `git commit -m "Add failing handoff test"`. Verify (CI): `hip-selftest` red.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Commit and push** `git commit -m "Add the hand-off stale-read check"`. Verify (CI): all jobs green; zero scratch; `probes.json` has `handoff_inv: true` once Task 36 is in. If it is `false`, mode 1's acquire did not compile to the two invalidates; report that to the owner before any home run.

### Task 40: Selftest check `paging`, the WDDM paging threshold (CI, then home)

Spec: section 5, collector C4b. The one check allowed past the VRAM reserve; the owner approved it with `--allow-overcommit` only, run last. It changes no setting. It only allocates, reads and frees.

**Files:**
- Modify: `csrc/amd/checks_paging.hpp` (replaces the stub)

**Interfaces:**
- Runs only with `--allow-overcommit`. It sweeps from `--paging-from-mib` to `--paging-to-mib`. Task 34 parses all three.
- Total usage is the card's total minus free, from `hipMemGetInfo`, so it counts what other programs hold. The check allocates 256 MiB slabs until total usage reaches the start, then one slab per step. Each new slab is filled once.
- **At each step** it streams every slab held so far, one whole slab per launch with `k_amd_stream_sum`, in order, and does that three times. A slab's rate at the step is the best of its three. A launch is 0.3 ms at 858 GB/s and under 250 ms down to 1.1 GB/s. A slab's first rate is its rate at the step it was allocated.
  - Why all slabs: reading only the first and the newest would keep those two recently used and let WDDM page the middle ones unseen.
  - Why whole slabs and best of three: 256 MiB is past the 96 MiB cache, and a single 80 us read trips on compositor jitter.
- On Windows it records the DXGI local budget and current usage at each step through `IDXGIAdapter3::QueryVideoMemoryInfo`. The adapter is the one whose `AdapterLuid` equals the HIP device's `luid` (`hipDeviceProp_t`); when that field is all zero, the adapter with vendor id 0x1002 and the most dedicated memory. `dxgi_match` says which: `luid`, `vendor` or `none`. All of it is under `#ifdef _WIN32`, linked with `#pragma comment(lib, "dxgi")`, so no build script changes. Elsewhere the two arrays are `null`.
- It stops one step past the first of: an allocation fails (`alloc_failed`); a slab's rate is under half of its first rate (`rate_drop`); DXGI usage exceeds DXGI budget (`over_budget`); the end is reached (`end`). Then it frees every slab. One half is the cutoff because paging costs a factor of ten or more and noise does not.
- `threshold_mib` is the total at the last step before the stop condition. `usable_mib` is `threshold_mib - 1024`.
- `metrics`: `threshold_mib`, `usable_mib`, `stop_reason`, `steps`, `total_mib[]`, `gbps_min[]` (the slowest slab per step), `slow_slab[]` (its index), `dxgi_budget_mib[]`, `dxgi_usage_mib[]`, `dxgi_match`, `meets_512k` (`usable_mib >= 21811`, 21.3 GiB: the default profile's high figure), `meets_1m` (`usable_mib >= 22221`, 21.7 GiB).
- Pass: every stream sum equals the host's value for its slab, and no launch exceeded 250 ms. A low threshold is a result.
- A device reset during the sweep ends the selftest process. `run.py` then reports the step as failed, with no verdict.

- [ ] **Step 1: Write the failing test**: with the flag and no device, the `paging` line is refused and no longer says `not built`.
- [ ] **Step 2: Commit and push** `git commit -m "Add failing paging sweep test"`. Verify (CI): `hip-selftest` red.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Commit and push** `git commit -m "Add the WDDM paging threshold sweep"`. Verify (CI): all jobs green, on the Linux and the Windows build.

### Task 41: Selftest checks `ntload` and `phase` (CI, then home)

Spec: technique 10 with collector C10; technique 20 with collector C25.

**Files:**
- Modify: `csrc/amd/checks_stream.hpp` (replaces the stub)

**Interfaces:**
- Grid: `occ_grid(x, <kernel>, 256)` workgroups of 256 threads (Task 34a: `occ * x.cus` from the occupancy query; fails with `no occupancy`). `occ` and `workgroups` go into `metrics`.
- **`ntload`.**
  - `k_amd_nt_stream(const u4v* p, size_t n, uint32_t* out)` is `k_amd_stream_sum` with each load written as `__builtin_nontemporal_load(p + i)`, where `typedef uint32_t u4v __attribute__((ext_vector_type(4)))`. The builtin rejects HIP's `uint4` struct. Which cache-policy bit it sets, if any, is read from the disassembly (`nt_bits` in `probes.json`, Task 36); the check does not know it.
  - `k_amd_state_rw(state, state_words, kv, kv_words, out)`: reads a 60 MiB buffer, adds 1 to every word and writes it back, then reads a 20 MiB buffer; normal loads and stores; both sums to `out`. This is a step's state and KV traffic.
  - One round: stream a 2.4 GiB weight buffer, then run `k_amd_state_rw`, each timed. Case A streams the weights with `k_amd_stream_sum`, case B with `k_amd_nt_stream`. 10 rounds of each, A and B alternating; medians.
  - `metrics`: `ms_state_after_normal`, `ms_state_after_nt`, `state_ratio` (the first over the second), `gbps_weights_normal`, `gbps_weights_nt`, `weights_ratio` (nt over normal), `meets_1p3x` (`state_ratio >= 1.3`), `meets_weights_ok` (`weights_ratio >= 0.97`).
  - Pass: all sums equal the host's (the state buffer's expected value follows from the round count); no launch over 250 ms.
- **`phase`.**
  - 256 spans of 1,204,224 B each (one pure IQ3_XXS expert: 12,288 blocks of 98 B), in one buffer with a slot stride of 1,208,320 B (295 pages of 4 KiB): 295 MiB.
  - Span `i` starts at `i * stride + ph(i)`. Three layouts: `same`, `ph = 0`; `spread16`, `ph = (i % 16) * 256`; `random`, `ph = (mix32(i) % 16) * 256`.
  - `k_amd_phase_read`: a grid of 256 workgroups of 256 threads, workgroup `i` reads span `i`; thread `t` reads every 256th 16-byte word from word `t` and sums. 10 launches per layout, the layouts interleaved; `gbps_<layout>` is the median, `256 * 1204224` bytes over the launch time.
  - `metrics`: `gbps_same`, `gbps_spread16`, `gbps_random`, `gain_pct` (`100 * (max(gbps_spread16, gbps_random) / gbps_same - 1)`), `noise_pct` (the 9th over the 2nd of the 10 `same` launches, minus 1, in percent), `meets_5pct` (`gain_pct >= 5 && gain_pct > 2 * noise_pct`).
  - The gain is one-sided on purpose. Best over worst would also be large when spreading hurts.
  - Pass: all sums equal the host's; no launch over 250 ms.

- [ ] **Step 1: Write the failing test**: neither line says `not built`.
- [ ] **Step 2: Commit and push** `git commit -m "Add failing stream probe tests"`. Verify (CI): `hip-selftest` red.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Commit and push** `git commit -m "Add nontemporal load and address phase checks"`. Verify (CI): all jobs green; zero scratch. After Task 36 is in, read `nt_bits` in `probes.json`. An empty list means the builtin sets no policy on gfx1100; that ends technique 10 and is reported to the owner before any home run.

### Task 42: Selftest checks `iu4ord` and `hwid` (CI, then home)

Spec: collectors C11 (the pairing part) and C8.

**Files:**
- Modify: `csrc/amd/checks_probe.hpp` (replaces the stub)

**Interfaces:**
- **`iu4ord`.** Revision 2 tried to read the K order of the nibbles. That cannot be seen and does not matter: if A and B pack K the same way, any order gives the same product. What matters is that nibble `p` of A meets nibble `p` of B.
  - `k_amd_iu4_probe` runs `__builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(false, a, false, b, c, false)` in registers. An operand is two words per lane: 16 nibbles, K = 16.
  - For `p` in 0..15, two tiles. A has the value 1 in nibble `p` of every lane and 0 elsewhere. B has in every lane the value `q` in nibble `q` (first tile) or `15 - q` (second tile).
  - Every output cell of the first tile is `v1[p]` and of the second `v2[p]`. With same-position pairing `v1[p] == p` and `v2[p] == 15 - p`.
  - `metrics`: `pair_of` (16 values: `v1[p]` when `v1[p] + v2[p] == 15`, else -1), `pairs_same_position` (`pair_of[p] == p` for all p), `is_permutation`, `cells_uniform` (all 256 cells of a tile agree).
  - Pass: `cells_uniform` and no -1 in `pair_of`. If `pairs_same_position` is false, `r5n`'s register result has failed for the same reason and `pair_of` is the fix.
- **`hwid`.** Grid: `occ_grid(x, <kernel>, 256)` workgroups of 256 threads (Task 34a: `occ * x.cus` from the occupancy query; fails with `no occupancy`). `occ` and `workgroups` go into `metrics`.
  - `k_amd_hwid(uint32_t* out, uint32_t* avail)`. Builtin probe: the kernel is declared always; inside its body `#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(<builtin>)` uses the builtin and stores 1 to an output word, `#else` stores 0; the host reads the word. Nothing is behind `__has_builtin` at file scope. The builtin is `__builtin_amdgcn_s_getreg`, with the constant `(31 << 11) | 23`: register `HW_REG_HW_ID1` (id 23 in LLVM's `SIDefines.h`, from memory), offset 0, width 32. `probes.json`'s `hwid_reg` confirms the register by name. If it is `false` the id is wrong: stop and report.
  - Thread 0 of each workgroup stores the value. 1,000 launches.
  - A second word in the same kernel reports `__builtin_amdgcn_s_setprio` the same way; the kernel calls it once with 0 when it exists.
  - No source here gives the bit layout, so the check reports the layout instead of assuming one. `metrics`: `has_getreg`, `has_setprio`, `distinct_values`, `field_or`, `field_and`, `varying_mask` (`field_or & ~field_and`), `runs` (for each run of adjacent varying bits: its low bit, width and number of distinct values), `stable` (the set of values with the lowest run masked out is the same in the first and the last 100 launches), `meets_readable` (`has_getreg && varying_mask != 0 && stable`).
  - Pass: a value was stored for every workgroup of every launch, or `has_getreg` is false.

- [ ] **Step 1: Write the failing test**: neither line says `not built`.
- [ ] **Step 2: Commit and push** `git commit -m "Add failing probe tests"`. Verify (CI): `hip-selftest` red.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Commit and push** `git commit -m "Add IU4 nibble pairing and hardware id probes"`. Verify (CI): all jobs green; zero scratch.

### Task 46: Selftest check `primeq`, primitive bit-equality on the card (CI, then home)

Spec: rules K1 and K9, collector C23 (card part). Neon claims FP16 WMMA is not exact on integers. This check settles it, and the same question for dot2acc, on mixed-sign inputs.

**Files:**
- Modify: `csrc/amd/checks_primeq.hpp` (replaces the stub of Task 34a)

**Interfaces:**
- **Data,** built on the host and uploaded: 4,096 tiles. A tile is 16 weight rows and 16 activation columns of K = 256 int8 each. Weights are grid values with a sign, size at most 62; activations are in -127..127. A tile's class is its index modulo 8:
  - 0: random weights and activations (`mix32`).
  - 1: every weight 62, every activation 127. Each sum is 2,015,744.
  - 2: every weight 62; activation 127 at even k, -127 at odd k. Each sum is 0.
  - 3: at k = 0 weight 62 and activation 127; elsewhere weight -4 and activation 1. Each sum is 6,854.
  - 4: the class-0 tile four places before it, with k reversed in both operands. Each sum equals that tile's.
  - 5: weight 62 with the sign of `(-1)^(k / 16)`, activation 127: the partial sum swings with every WMMA step.
  - 6: all zero but one k, `(tile / 8) % 256`, with weight -62 and activation 127.
  - 7: random weights; activation 127 or -127 by `mix32`.
  - Every sum is under 2^21 in size, so it is exact in FP32 whatever the order.
- **Kernels,** one output per (tile, row, column), 1,048,576 each. Grid: 4,096 / 8 workgroups of 256 threads, one tile per wave.
  - `k_amd_peq_iu8`: 16 steps of `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false)`, int32 out.
  - `k_amd_peq_sudot4`: 64 `__builtin_amdgcn_sudot4(true, w, true, x, acc, false)` per output, int32 out.
  - `k_amd_peq_f16`: operands converted to `_Float16`; 16 steps of `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32`, the FP32 accumulator carried through; float out.
  - `k_amd_peq_dot2`: 128 `__builtin_amdgcn_fdot2` per output in one chain, float out. Builtin probe: the kernel is declared always; inside its body `#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(<builtin>)` uses the builtin and stores 1 to an output word, `#else` stores 0; the host reads the word. Nothing is behind `__has_builtin` at file scope. The word gives `has_fdot2`.
- The host computes each sum in int64.
- `metrics`: `outputs` (1,048,576), `iu8_bad`, `sudot4_bad`, `f16_bad`, `dot2_bad` (outputs whose bits differ from the host's sum, as int32 or as `(float)sum`), `f16_max_abs_err`, `dot2_max_abs_err`, `f16_first_bad_class` and `dot2_first_bad_class` (-1 for none), `has_fdot2`, `f16_exact` (`f16_bad == 0`), `dot2_exact` (`has_fdot2 && dot2_bad == 0`).
- Pass: `iu8_bad == 0`, `sudot4_bad == 0`, `f16_max_abs_err <= 64`, and `dot2_max_abs_err <= 64` when the builtin exists. The integer primitives must be exact. For the two FP primitives exactness is the result, in `metrics`; the bound of 64 only catches a wiring mistake.
- One differing output of 1,048,576 makes `f16_exact` or `dot2_exact` false. That is the kill: the primitive leaves rule K9's set.

- [ ] **Step 1: Write the failing test**: the `primeq` line no longer says `not built`.
- [ ] **Step 2: Commit and push** `git commit -m "Add failing primitive equality test"`. Verify (CI): `hip-selftest` red.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Commit and push** `git commit -m "Add the on-card primitive bit-equality check"`. Verify (CI): all jobs green; zero scratch.

### Task 43: Engine dump flags for the offline analyses (CI)
Built on `amd/p1b-t43` from the text below. Revision 3 changes nothing in it. Its dump layout is now written down in "Shared formats" as built, and Task 44's guess matches it. Neon's four questions are answered by the code: the layers are QSA indices 0 and 9; the file name carries the threshold and the JSON the real position; `tree_experts` transposes the slots; a dump on a prefill chunk is 0.13 to 0.25 GB, not 0.5 to 2 GiB. Task 45 runs it on a 250,000-token prompt with `--dump-idx-at 65536,245760`.

Two analyses need data the engine does not log yet. Both flags are AMD build only, inside `#ifdef Q4_AMD_HIP`, and change no output.

**Files:**
- Modify: `csrc/amd/snap_trace.hpp` (`tree_record` gains the `ex` array)
- Modify (under `#ifdef Q4_AMD_HIP`): `csrc/engine_iq.cu`: the router host copies of Task 28, the tree record of Task 27, the QSA block after `k_qsa_topk_512grp_iq`, the flags, the argument checks, the `--caps` line
- Test: `tests/amd/test_snap_trace.cpp`, `tests/amd/test_engine_flags.sh`

**Interfaces:**
- `--trace-tree-experts` needs `--trace-tree`, `--trace` and `--trace-u`, as `--trace-router` needs the last two; else exit 1 with `ERROR: --trace-tree-experts needs --trace-tree, --trace and --trace-u`. Task 28 copies each layer's routed ids to the host for layers 1 to 39. This flag copies layer 0's as well and writes all 40 into the round's tree record as `ex`, in the format of "Shared formats". It uses Task 28's host slots and copy pattern. By the ledger's ruling, a run with this flag gives no timing.
- `--dump-idx <dir>` with `--dump-idx-at a,b` (default `65536,262144`): at the first non-verify step at or after each position, for QSA layers 0 and 9, copy the keys, key scales, queries, query scales, scores and the selected groups to the host and write the pair of files of "Shared formats". It runs only on the sparse path. A run whose context never reaches a position writes no file for it. Refused with `--pf-elide-last` (`ERROR: --dump-idx cannot be used with --pf-elide-last`).
- The `--caps` line becomes `AMD_CAPS trace-tree trace-router pf-elide-last pf-head tree-experts dump-idx`.
- `tests.test_nvidia_isolation` stays OK.

- [ ] **Step 1: Write the failing tests.** `test_snap_trace.cpp`: `tree_record` with an `ex` array of `n * 320` ints writes it; without, the record is as before. `test_engine_flags.sh`: the two refusals; `--dump-idx /proc/nonexistent/x` with the model files fails on the directory; `--caps` prints the new line.
- [ ] **Step 2: Commit and push** `git commit -m "Add failing dump flag tests"`. Verify (CI): `host-cpp` and `hip-linux` red.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Verify (local)** `python -m unittest tests.test_nvidia_isolation -v`. Expected: OK.
- [ ] **Step 5: Commit and push** `git commit -m "Log per-node experts and dump indexer keys"`. Verify (CI): all jobs green.

### Task 44: Offline analysers (local)

One module, five analyses over home logs and dumps. Stdlib only, Python 3.12 syntax. They fit in one task: they share the readers and the fold rule.

**Files:**
- Create: `tools/amd/offline.py`
- Test: `tests/test_amd_offline.py`

**Interfaces:**
- Consumes: `tree_oracle.read_tree`, `walk`, `streams`, `accepted_on`, `build_tree`; `trace.read_trace`; `gguf_inspect.read_gguf`.

| Function | Input | What it computes | Verdict | New engine flag |
|---|---|---|---|---|
| `anchor_hits(records, ks=(1, 2, 4))` | `tree.jsonl` | For each drafted round, the real pair (stop node, bonus token) from `walk`. Guesses: every tree node that could be a stop, with each candidate of the next position's row that is not already its child; ranked by the node's path probability times the candidate's probability. `hit_rate[K]` is the share of rounds whose real pair is in the top K. A round accepted to the last position has no guess and counts as a miss. Also `full_accept_share` | Technique 17: `keep` at `hit_rate[4] >= 0.30` on code or `>= 0.50` on chat; else `drop` | None |
| `shortlist_coverage(records, steps, n_static=4096)` | `tree.jsonl` and `steps.jsonl` of one run | The shortlist for a round: the prompt's and the output's token ids so far, the top 64 of each node of the previous verify record, and the `n_static` most frequent ids of the other fold's streams. `coverage` is the share of accepted drafted tokens inside it; `mean_size` its size | Technique 19: `keep` at `coverage >= 0.998` | None. The run adds `--trace` beside `--trace-tree`. `no_data` when verify records carry no top-64 rows |
| `union_sim(records, folds)` | `tree.jsonl` with `ex` | A table of each token id's most frequent experts per layer, fitted on the other fold. Trees are rebuilt from the logged candidates by best-first search on `probability / (1 + lam * added)`, `added` being the predicted experts not yet in the round's union, for `lam` in `(0, 0.5, 1, 2)`. Tokens per round by `accepted_on`; round time by `9.20 ms + 0.055 ms * (U - U_logged)`, U being distinct experts per layer. `gain_pct` is the best tokens per millisecond against `lam = 0`. Also `u_logged`, the measured U of real rounds | Technique 5: `keep` at `gain_pct >= 3` | `--trace-tree-experts` |
| `pq_fraction(dump_dir, sample=4096)` | The indexer dumps | Per dump and query: the threshold bin from the dumped scores, by the reference's bin rule. Codebooks: 256 keys drawn at random per 32-dimension subspace. For `sample` random groups: the upper bound, the sum over heads of `relu((q . code + sum of norm(q_m) * rho_m) * scales)`, with residual norms rounded up. `fraction` is the share whose bound reaches the threshold bin. It asserts that every bound is at or above the dumped score, and that the dumped selection equals the bin rule on the dumped scores | Technique 18: `keep` at `fraction <= 0.10` at the 262,144 dump | `--dump-idx` |
| `iq3_entropy(gguf_path, max_mib=256)` | The trunk GGUF | Over up to `max_mib` of each IQ3_XXS expert tensor: order-0 entropy of the index bytes, of the 7-bit sign fields and of the 4-bit scales. `bits_per_weight` is their sum per weight plus the 16 bits of `d` per 256. Also the share of magnitude 62 (C17) | Qwen #4: `drop` when `bits_per_weight > 2.9`, else `keep`. `no_data` when the file has no IQ3_XXS tensor | None |

- Every tree-log verdict is `no_data` under `MIN_ROUNDS` (500) rounds, or when its input is missing.
- `pq_fraction` is pessimistic: random codebooks bound worse than trained ones. A `drop` from it is weak and a `keep` is strong. The result says so in `note`.
- CLI: `python -m tools.amd.offline {anchor,shortlist,union,pq,entropy} ... --out result.json`; exit 1 with the error on stderr, else 0 whatever the verdict.

- [ ] **Step 1: Write the failing test** (records and dumps built in the test)

```python
def test_anchor_hit_when_bonus_is_next_candidate(self):
def test_anchor_full_accept_round_is_a_miss(self):
def test_anchor_rank_uses_path_probability(self):        # the pair of the likelier node comes first
def test_anchor_no_data_under_500_rounds(self):
def test_shortlist_counts_only_accepted_draft_tokens(self):
def test_shortlist_static_ids_come_from_the_other_fold(self):
def test_shortlist_without_top64_is_no_data(self):
def test_union_lam_zero_reproduces_logit_tree(self):     # equals tree_oracle.build_tree
def test_union_prefers_node_that_reuses_experts(self):
def test_union_without_ex_is_no_data(self):
def test_pq_bound_never_below_score(self):
def test_pq_threshold_follows_bin_rule(self):            # 600 equal scores: the first 512 by index are selected
def test_pq_fraction_on_clustered_keys_is_small(self):
def test_entropy_of_uniform_bytes_is_8_bits(self):
def test_entropy_counts_magnitude_62(self):
def test_cli_exits_zero_on_drop(self):
```

- [ ] **Step 2: Run** `python -m unittest tests.test_amd_offline -v` (local). Expected: FAIL, module missing.
- [ ] **Step 3: Implement `tools/amd/offline.py`.**
- [ ] **Step 4: Run** again. Expected: 16 tests OK.
- [ ] **Step 5: Commit** `git commit -m "Add the offline analysers for anchors, shortlist, union trees, indexer bounds and entropy"`

### Task 44a (fix): offline analysers for revision 3 (local)

Task 44 is built on `amd/p1b-t44` (`a2bad9f`), 20 tests. Its guess of the dump layout matches what Task 43 built, so no rename is needed. This fix changes four analysers and adds four. Stdlib only, Python 3.12 syntax.

**Files:**
- Modify: `tools/amd/offline.py`, `tests/test_amd_offline.py`

**Changes to built functions:**
- **`_read_dump`** reads a section by offset and one query row at a time. It never loads a whole `scores` section: that is up to 252 MB.
- **`pq_fraction(dump_dir, sample=4096, max_queries=64, min_pos=245760, seed=0)`.**
  - The threshold is the fast path's rule (spec section 1.5, [Call]): for a query, `t512` is the 512th best of its valid scores by the exact rule (NaN last, ties to the lower index). `fraction` is the share of sampled groups whose bound is at or above `t512`.
  - At most `max_queries` queries per dump, evenly spaced over the chunk. A query with 512 or fewer valid groups is skipped.
  - Every step of the bound is rounded outward with `nextafter`: each sub-norm, each product, the sum, and the scale product. The 1e-5 slack is removed; a bound below its dumped score raises `ValueError`.
  - The assert that the dumped selection equals `bin_select` of the dumped scores stays. The dump comes from the reference path, which uses the bin rule. It is a check of the dump, not of the fast path.
  - The verdict uses every dump with `pos >= min_pos`, QSA indices 0 and 9 averaged, each also reported. `no_data` when there is none.
- **`union_sim`.**
  - `added` is the number of predicted (layer, expert) pairs not yet in the round's union, divided by 40: a per-layer mean, 0 to 8. As built it was the sum over layers, 0 to 320, which made every `lam` a near-total penalty.
  - `lam` in `(0, 0.05, 0.1, 0.25, 0.5, 1, 2)`.
  - A token not seen in the fit fold is priced at the fit fold's mean `added` per token, not at zero.
  - New result `table_recall`: over the eval fold's logged nodes, the share of their measured (layer, expert) pairs that the table predicted.
  - Verdict: `keep` at `gain_pct >= 3 && table_recall >= 0.5`; else `drop`. A context-free table that predicts poorly overstates reuse, and the recall bar stops that from giving a keep.
- **`shortlist_coverage`.**
  - New result `lost_share`: over the accepted drafted tokens (`out_ids[:-1]` of tree and linear rounds), the share that is outside the shortlist or follows such a token in its round. A miss ends the round there.
  - Verdict: `keep` at `lost_share <= 0.0065`; else `drop`. `coverage` stays as a record.
  - It uses all `n` top-64 rows of the previous verify record. `no_data` when any verify record carries fewer rows than its `n`.
  - The bonus token is not counted: it comes from the target's head, not from the shortlist.
- **`anchor_hits`**: the path probability uses the engine's `temp = 1.25` and `decay = 0.95`, as `tree_oracle.build_tree` does, not a plain softmax.
- **`iq3_entropy(gguf_path, max_mib=16, max_tensors=64)`**: the defaults drop so a run takes minutes, not hours. The tensors are the first `max_tensors` IQ3_XXS tensors in file order.

**New functions:**

| Function | Input | What it computes | Verdict |
|---|---|---|---|
| `rule_overlap(dump_dir, max_queries=64, min_pos=245760)` | The indexer dumps | Per sampled query: the size of (exact top 512 of the dumped scores) ∩ (`bin_select` of them), over 512. `median`, `p10`. Also `thresh_bin_share`: the share of the bin rule's picks that came from its threshold bin | C30. `keep` at `median >= 0.90`: the [Call] stands as it is. Else `drop`: the owner is told |
| `kv_union(dump_dir, max_windows=64, min_pos=245760)` | The indexer dumps | For windows of 8 consecutive queries: distinct groups in the union of their exact top-512 sets, over 4,096. `union_share` is the mean | C32, technique 21. `keep` at `union_share <= 0.50` |
| `tensor_classes(gguf_path)` | A GGUF | Bytes and tensor counts per (class, type). Class by name: `token_embd`; `output` (the head); `per_layer_token_embd`; names containing `router`; names containing `exps` (experts); everything else `dense` | C16. No verdict |
| `bin_select` (built) | | The float32-exact copy of the reference rule. Its text is now the 7 steps of spec section 1.5 | |

- CLI gains `overlap`, `kvunion` and `classes`.

- [ ] **Step 1: Write the failing tests** (records and dumps built in the test)

```python
def test_pq_threshold_is_exact_top512(self):             # 600 groups, one clear top 512: fraction counts bounds >= the 512th score
def test_pq_skips_queries_with_512_or_fewer_groups(self):
def test_pq_bound_rounds_outward_without_slack(self):    # a bound below its score raises
def test_pq_reads_one_query_row_at_a_time(self):         # a dump whose scores section is 64 MiB of zeros runs under a small memory cap
def test_union_added_is_a_per_layer_mean(self):
def test_union_unseen_token_gets_the_mean_price(self):
def test_union_low_table_recall_is_a_drop(self):
def test_shortlist_lost_share_counts_tokens_after_a_miss(self):
def test_shortlist_short_top64_rows_is_no_data(self):
def test_anchor_uses_temp_and_decay(self):
def test_rule_overlap_equal_scores(self):                # 600 equal scores: both rules take the first 512, overlap 1.0
def test_rule_overlap_threshold_bin_by_index(self):      # scores rising with index inside one bin: overlap below 1.0
def test_kv_union_identical_queries_is_one_eighth(self):
def test_tensor_classes_by_name(self):
```

- [ ] **Step 2: Run** `python -m unittest tests.test_amd_offline -v` (local). Expected: the new tests FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** again. Expected: 34 tests OK.
- [ ] **Step 5: Commit** `git commit -m "Fix the offline analysers for the exact top-512 rule and add overlap, union and class reports"`

### Task 45: Home runs `day-one` and `offline` (local, then home)

**Files:**
- Modify: `tools/amd/run.py`, `docs/amd/HOME_RUNS.md`
- Test: `tests/test_amd_run_subcommands.py`

**Interfaces:**
- Consumes: `_caps`, `_target`, `_checks`, `Run`, `_launch`, `_engine`, `_engine_files`, `_accuracy`, as Task 33 uses them; `offline` (Tasks 44, 44a); the checks of Tasks 30a to 46; the flags of Task 43; `probes.json` beside `selftest_exe`.
- `experiments` (built) changes in two places: its `r1m` step adds `--table <ple_gguf> --hold-mib 8192`; `_TARGETS` gains `("n1_touch", "r12", "meets_touch_1p3x")`.
- `_caps` (built) changes in one place: it skips the `caps_engine` step when it is given no engine token, so `day-one` needs no engine and no model.
- New subcommands, registered in `SUBCOMMANDS`. `--quick` applies to both.

| Subcommand | Steps | `results` and pass rule |
|---|---|---|
| `day-one` | `caps` (selftest names `dot2 cgemm primeq handoff ntload phase iu4ord hwid paging`; no engine token). `selftest`: `--check r0,r5,cgemm,primeq,dot2,handoff,ntload,phase,iu4ord,hwid`. When R0's line is missing or its `pass` is not true the run ends with `failed_step: r0`; `paging` does not run. `probes`: read `probes.json`. Last, unless `--no-paging`: `paging`: `--check paging --allow-overcommit` | `checks`; `probes` (`{"source": "missing"}` when the file is absent); `verdicts` and `errors` (table below); `exact_prefill_goal`. Needs `selftest_exe` only: no model is loaded. Failed when `caps` fails, R0 does not pass, a check line is missing, a check reports `pass: false`, a step exits non-zero, or `probes.json` is absent (`failed_step: probes`; every other verdict is still reported). Never failed by a `drop` |
| `offline` | `caps` (engine tokens `trace-tree tree-experts dump-idx`). `code`: HumanEval as `tree-log` runs it, `--mode dflash2`, with `--max-seq 65536 --trace-tree <d> --trace <d> --trace-u --trace-tree-experts` (`--he-limit 20` with `--quick`). `chat`: the 4 prose prompts, `ENGINE --max-seq 65536 --max-new 1024 --mode dflash2` and the same four flags. `idx`: one prompt of 250,000 tokens built as `gate-a` builds its long prompt, `ENGINE --max-seq 262144 --mode nospec --max-new 8 --dump-idx <d> --dump-idx-at 65536,245760` (skipped with `--quick`). Then `anchor`, `shortlist` and `union` on each of code and chat; `pq`, `overlap` and `kvunion` on the dumps; `entropy` on `iq3_gguf` when the config has it, else on `trunk_gguf`; `classes` on `trunk_gguf` | One result per analysis with its source file; `verdicts`; `errors`. Failed when `caps` fails, a run exits non-zero, a log is missing, or an analyser raises. A `drop` or `no_data` is not a failure. After a failed `idx` the other analyses still run |

- `chat` uses `--mode dflash2`, not `both`: `both` would mix nospec steps into the step trace that `shortlist` reads. `tree-log` (built) keeps `both`; it needs the parity lines.
- The `idx` prompt is 250,000 tokens under `--max-seq 262144`. Revision 2's 270,000 under 300,000 is past the 256K band of the parent's memory table on the 4-bit trunk.
- **`day-one` verdicts.** Each is `keep`, `drop` or `no_data`. Rows marked `_target` use it on the named metric: `no_data` when the line is missing, `pass` is false, or the metric is absent.

| Verdict | Check | Rule | Keep or kill number | Decides |
|---|---|---|---|---|
| `wmma_peak` | `r5` | `_target`, `meets_93tflops` | sustained register-only FP16 WMMA at least 92.6 TFLOPS | Exact prefill |
| `gemm_go` | `cgemm` | `_target`, `meets_79tflops` | int8 form at least 78.7 TFLOPS | Exact prefill; rule K2 |
| `gemm_go_10` | `cgemm` | `_target`, `meets_74tflops` | at least 74.3: enough only if non-GEMM time is 10% | Exact prefill |
| `gemm_floor` | `cgemm` | `_target`, `meets_68tflops` | at least 68 | Exact prefill |
| `f16_arm` | `cgemm` | `_target`, `meets_f16_1p10` | FP16 form 1.10x the int8 form | Whether rule K1's arm earns a Gate B run |
| `ring` | `cgemm` | `_target`, `meets_ring_1p10` | ring 1.10x the FP16 form | Carbon #6 |
| `fewcol` | `dot2` | `_target`, `meets_6p4` | best exact primitive at 6.4 T MAC/s useful, 4 columns | Technique 16; peak |
| `lut` | `dot2` | `_target`, `lut_beats_reg` | table 1.10x in-register decode | Carbon #4 |
| `dot2acc` | `dot2` | `_target`, `dot2_beats_sudot4` | builtin present, exact on integers, 1.15x the best `sudot4` | Mythos #2 |
| `k9_f16` | `primeq` | `_target`, `f16_exact` | zero differing bits in 1,048,576 outputs | Rule K9 |
| `k9_dot2` | `primeq` | `_target`, `dot2_exact` | the same | Rule K9 |
| `handoff` | `handoff` | below | no stale read behind an acquire; the control sees stale reads; 1.10x atomics | Rule K7 |
| `fresh` | `handoff` | `_target`, `fresh_beats_acq` | fresh blocks clean and 1.15x the acquire form | Rule K7's alternative |
| `ntload` | `ntload` | below | state step 1.3x faster; weights no more than 3% slower | Technique 10 |
| `phase` | `phase` | `_target`, `meets_5pct` | 5% over the single phase and twice the noise | Technique 20 |
| `affinity` | `hwid` | `_target`, `meets_readable` | ids readable and stable | Technique 6's affinity part |
| `setprio` | `hwid` | `_target`, `has_setprio` | the builtin exists | Whether C9 can be built |
| `paging` | `paging` | `_target`, `meets_512k` | usable at least 21,811 MiB | The default profile in VRAM |
| `paging_1m` | `paging` | `_target`, `meets_1m` | usable at least 22,221 MiB | 1M in VRAM; technique 15 |

  - `handoff`: `no_data` by `_target`'s own reasons, or when `sees_stale` is false (the test was blind; `errors` says so). Else `drop` when `acq_clean` is false. Else `keep` when `meets_acq_1p1x`, `drop` when not.
  - `ntload`: `no_data` when `probes.json` is absent or its `nt_bits` is `null`. `drop` when `nt_bits` is `[]`: the builtin set no policy, so both cases ran the same code. Else `keep` when `meets_1p3x` and `meets_weights_ok`, `drop` when not.
  - The pair counts of `probes.json` are recorded under `results["probes"]` and feed no verdict. So a Linux count cannot kill what the Windows binary does.
  - `iu4ord` has no verdict; `results["iu4_pairing"]` carries `pair_of` and `pairs_same_position`.
  - `exact_prefill_goal`, a label for the owner, not a decision. `no_data` when `wmma_peak`, `gemm_go` or `gemm_floor` is `no_data`. Else `stop` when `wmma_peak` or `gemm_floor` is `drop`. Else `stretch` when `gemm_go` is `keep`. Else `short`: the rate is between 68 and 78.7 and the floor is restated to it. `results` also carries `nongemm_budget_pct` beside the label.
- **`offline` verdicts** are the analysers' own (Tasks 44 and 44a).
- `docs/amd/HOME_RUNS.md`. Under "Get the Windows build": steps 10 and 11 need the CI artifact built after this revision, and `probes.json` must stay beside the executables; a tree built at home with `build_home.ps1` has no `probes.json`, and `day-one` then fails at `probes` with the other verdicts still listed. Step 8 gains one line: the mailbox soak now reads the PLE file and holds 8 GiB of RAM; use the desktop normally, with a browser and a video open, and the display on the XTX. Under "Steps, in order":
  - `10. python -m tools.amd.run day-one --config home.json`. No model needed. About fifteen minutes. It ends with a memory sweep that fills the card on purpose, so the desktop may slow down for a few seconds. Run it once on an idle desktop and once with a browser and a 4K video playing, and send both directories. `--no-paging` skips the sweep.
  - `11. python -m tools.amd.run offline --config home.json`. Logs HumanEval and the chat prompts with extra fields, runs one 250K-token prompt, then scores everything offline. No number from this run is a speed.

- [ ] **Step 1: Write the failing tests** (doubles as in the file; the selftest double takes the metrics to print per check; a `probes.json` fixture sits beside it)

```python
class DayOne(EngineBase):
    def test_day_one_all_keep(self):                       # every verdict "keep", exact_prefill_goal "stretch"
    def test_day_one_old_selftest_fails_at_caps(self):     # --list lacks primeq -> failed_step "caps"
    def test_day_one_r0_false_stops_before_paging(self):   # failed_step "r0"; no "paging" step
    def test_day_one_stub_is_no_data(self):                # cgemm pass false, note "not built" -> failed, verdict "no_data"
    def test_day_one_missed_targets_are_drops(self):       # every meets_* false, every pass true -> status ok
    def test_day_one_goal_short_between_68_and_79(self):   # meets_68tflops true, meets_79tflops false -> "short"
    def test_day_one_goal_stop_under_68(self):
    def test_day_one_goal_stop_on_wmma_peak(self):         # meets_93tflops false -> "stop"
    def test_day_one_handoff_blind_is_no_data(self):       # acq_clean true, sees_stale false -> "no_data"
    def test_day_one_handoff_stale_behind_acquire_is_drop(self):
    def test_day_one_ntload_without_policy_is_drop(self):  # nt_bits [] and meets_1p3x true -> "drop"
    def test_day_one_ntload_needs_weights_ok(self):
    def test_day_one_pair_count_zero_does_not_kill_dot2acc(self):   # dual_dot2acc_both 0, dot2_beats_sudot4 true -> "keep"
    def test_day_one_missing_probes_fails_at_probes(self): # other verdicts present
    def test_day_one_missing_builtin_is_a_drop(self):      # has_fdot2 false, pass true -> dot2acc and k9_dot2 "drop", status ok
    def test_day_one_paging_runs_last_with_flag(self):     # argv has "--allow-overcommit"; it is the last step
    def test_day_one_no_paging_skips_it(self):
    def test_day_one_loads_no_model(self):                 # no engine step in steps
class Offline(EngineBase):
    def test_offline_reports_all_analyses(self):           # anchor, shortlist, union x2; pq, overlap, kvunion, entropy, classes
    def test_offline_old_engine_fails_at_caps(self):       # AMD_CAPS lacks dump-idx
    def test_offline_chat_runs_dflash2(self):              # argv has ["--mode", "dflash2"], ["--max-seq", "65536"], ["--max-new", "1024"]
    def test_offline_idx_prompt_fits_256k(self):           # argv has ["--max-seq", "262144"] and "65536,245760"
    def test_offline_quick_skips_idx(self):                # pq, overlap, kvunion "no_data", status ok
    def test_offline_idx_failure_keeps_other_results(self):
    def test_offline_drop_is_not_a_failure(self):
class Experiments(EngineBase):
    def test_experiments_r1m_gets_the_ple_table(self):     # argv has ["--table", cfg["ple_gguf"]] and ["--hold-mib", "8192"]
    def test_experiments_reads_touch_target(self):         # verdicts["n1_touch"]
```

- [ ] **Step 2: Run** `python -m unittest tests.test_amd_run_subcommands -v` (local). Expected: FAIL, unknown subcommands.
- [ ] **Step 3: Implement** the two subcommands, the two `experiments` changes and the `HOME_RUNS.md` lines.
- [ ] **Step 4: Run** `python -m unittest discover -s tests -v` (local). Expected: all OK.
- [ ] **Step 5: Commit and push** `git commit -m "Add day-one and offline home runs"`. Verify (CI): `python` green.
- [ ] **Step 6 (home, with the artifact of the last green run):** `day-one` twice, `experiments`, `tree-log`, `offline`. Expected: each directory has `summary.json` with a verdict per row above.

---

## Order and parallel work

Built and green on `amd/p1b`: **24, 25, 26, 27, 28, 29, 30, 33**. Built from revision 2 on their own branches: **34, 35, 43, 44**; they merge into `amd/p1b` first, as they are.

| Group | Tasks | Files | Runs |
|---|---|---|---|
| A, fixes on built code | **34a**, **35a**, **44a** | `selftest_amd.cpp` and stubs; `arith_host.hpp` and its test; `offline.py` and its test | Side by side, from `amd/p1b` with 34, 35 and 44 merged |
| B, fix on built code | **30a** | `selftest_amd.cpp` (metric lines of `r5n` and `r5`), `run.py` (`_TARGETS`) | After 34a: both edit `selftest_amd.cpp` |
| C, one header each | **31**, **32**, **39**, **40**, **41**, **42** | one `checks_*.hpp` each | After 34a, all side by side, and beside 30a. None edits `selftest_amd.cpp` |
| D, one header each | **36**, **37**, **46** | `checks_dot2.hpp`, `checks_cgemm.hpp`, `checks_primeq.hpp`; 36 also owns `probe_report.py` and the workflow steps | After 34a and 35a, side by side, and beside group C |
| E, last | **45** | `run.py`, `HOME_RUNS.md` | After 30a and 44a (it shares `run.py` with 30a and imports the analysers). It meets the checks only through doubles, so it does not wait for groups C and D |

- Up to three run at once at the start (34a, 35a, 44a), then up to ten (30a, six of group C, three of group D).
- 31 and 32 inherit commit `32c69e1` (the `stall_ticks` wait) and fix `21e2ef1` (the release store) through Task 26, which is on `amd/p1b`.
- The CLI test file gets one line per check task; the lines are independent. Task 34 already lists each stub on its own line so removals merge cleanly.
- `probes.json` covers kernels of Tasks 36, 37, 39, 41 and 42. Until a kernel exists its entry is `null`.
- 38 is dropped. 43 needs no fix.
- The integration branch for the home artifact is `amd/p1b` plus all of the above, one CI run green on it, before anyone runs step 10.

## Left for the Phase 2 plan

| Item | Why it is not here |
|---|---|
| N6, 4-bit expert activations in prefill | Not a small collector. The reference prefill feeds experts from int8 blocks on some paths and BF16 through BLAS on others, and the router reads the same buffer; a faithful rounding touches the gate/up and down launches in at least four dispatch branches, each needing its own `#ifdef` pair. Its kill number (148) is also for the IQ3_XXS track, and the owner's Gate B baseline is not in yet. |
| N7 and every lm_head bound (GLM T2, Qwen #7) | Needs the Q6_K head decoded and a dump of the head input. Three estimates put the bound far too loose. Parked in revision 3. |
| N3, block-2 accepted length | The log gives `p8`. The second number needs a second drafter pass at shifted positions, which changes the draft path rather than logging it. |
| A top-20 drafter head | A new kernel. `miss_depth_hist` says whether it is worth building. |
| The top-512 rule | Decided in the spec (section 1.5, [Call]): the exact top 512, as the built `topk512_exact`, R11 and R11c use. Task 44a measures its overlap with the reference's bin rule (C30). Nothing waits for Phase 2 unless that overlap is under 90% |
| N5 per token | Belongs to the fast prefill tape. Task 29 tests the exactness claim per chunk. |
| A trained LiteTree head, and prediction carry | Only if the oracle verdict is `keep`. |
| Dense-tensor kernels and their per-type rates (C33) | Rule K11 fixes the forms. The kernels are product kernels, not options, so no keep or kill hangs on a microbenchmark. R5 (built) already times `sudot4` GEMV and IU8 WMMA on streamed data; Task 44a's `classes` gives the bytes per type |
| Non-GEMM prefill time: QSA attention at head dim 256, GDN chunk-64 (C31) | No model-free form exists: the kernels to time are the fast-path kernels. Phase 2 builds them right after the GEMM, against a budget of 25.5 ms per 2K chunk together. Until then `cgemm` is judged at 78.7 TFLOPS, the bar for 15% |
| Fused top-64 in the lm_head epilogue | The greedy path is already fused in the reference (rule K12). The sampling form gains nothing on any floor metric |
| GDN prefill by WMMA triangular inverse (Carbon #7) | A design option that changes the sum order: Gate B. Effort L. It waits for C31 |
| The fallback if R1b fails | The spec's section 3B ranks what survives. No collector is needed: R1 and R1b are built |
| A VRAM PLE row cache (DeepSeek #10), WGP-paired tiles (ChatGPT #2) | Parked in revision 3: the first only if R1m fails, the second only if `hwid` finds the builtin. |
| Lazy commit, commit beside the drafter, the compressed-operand kernel itself | Design rules K1 to K9 are built in Phase 2. This plan only measures what they rest on. |

**Every collector of the spec, and where it is.** Neon's review listed some as unassigned; it did not have the spec.

| Collector | Where |
|---|---|
| C1 stage cost | Phase 2: it needs real stage bodies. R1b's step time is the base |
| C2 R12 at real occupancy | Task 31, part 2 |
| C3 mailbox on a real table | Task 32 |
| C4 frame pacing | Phase 2, first home session. Not in the owner's list for this revision |
| C4b paging threshold | Task 40 |
| C5 per-node experts and union trees | Task 43 (built), Tasks 44 and 44a |
| C6 prediction carry | Phase 2: it needs a host copy of the suffix-graft rule |
| C7 block-2 accepted length | Phase 2: it changes the draft path |
| C8 `HW_REG_HW_ID1` | Task 42 |
| C9 priority ping-pong | Probe in Task 42; the sweep in Phase 2 |
| C10 nontemporal loads | Task 41; the bits in Task 36's probe report |
| C11 IU4 pairing and rate | Task 42 (pairing); Task 30 (rate, built) |
| C12 threshold carry under shifts | Task 30 (built): R11c shifts its queries at step 32 and counts a list over 4,096 as a second pass. The overflow rate on its own is not split out; Phase 2 |
| C13 elision across turns, C14 GDN tree exactness, C15 1M addressing, C18 draft vocabulary misses | Phase 2. Not in the owner's list for this revision |
| C16 tensor bytes by class and type | Task 44a (`classes`) |
| C17 magnitude 62 | Task 44 (built, `share_62`) |
| C19 few-column kernel | Task 36 |
| C20 register-only WMMA | Task 30a |
| C21 compressed-operand GEMM | Task 37 |
| C22 hand-off | Task 39 |
| C23 primitive exactness | Task 35 (host, built); Task 46 (card) |
| C24 | Dropped |
| C25 address phases | Task 41 |
| C26 to C29 | Task 44 (built), fixed in 44a |
| C30 rule overlap, C32 KV union | Task 44a |
| C31 non-GEMM prefill time, C33 dense rates | Phase 2, above |

## Measurements the Phase 2 plan gets from this addendum

| Measurement | From | Decides |
|---|---|---|
| Baseline, logits-only, bigram and oracle accepted length; `p8`; candidates missed per depth | `tree-log` | LiteTree re-ranking; N3's first input; a wider head |
| Cross-workgroup second-touch GB/s at 4 to 96 MiB, with and without traffic; tape time and barrier wait with 28 KiB loads at 192 workgroups | `experiments` (R12) | Technique 4 in both forms; technique 10 against it |
| Next-layer router recall per layer | `experiments` | N1's expert part |
| Mailbox wait to p99.9 against a 10.73 GiB unpinned table, stale copies, page faults, over 30 minutes | `experiments` (R1m) | Technique 3, and whether R3b is still needed |
| Nibble columns against 8 IU8 columns, streamed | `experiments` (R5n) | Technique 13, at 15% |
| Second-pass rate and time with threshold carry | `experiments` (R11c) | Technique 7 |
| Equality with layer 39 elided in prefill | `experiments` | Technique 2 |
| Sustained register-only FP16 WMMA; the compressed-operand IQ3_XXS GEMM in its int8, FP16 and ring forms; the share of prefill time left for everything else | `day-one` | Whether exact prefill at 12,069 stays a goal; rule K1's arm |
| `sudot4`, table-fed `sudot4`, dot2acc and IU8 at 1 to 8 columns | `day-one` | Technique 16; peak |
| Bit-equality of IU8 WMMA, `sudot4`, FP16 WMMA and dot2acc on mixed-sign integers | `day-one` | Rule K9; Gate A |
| Stale reads behind an acquire, without one, and on fresh blocks; time per hand-off | `day-one` | Rule K7 |
| FP16 exactness of integer operands; share of scaled FP16 weights that round | CI (Task 35) | Rule K1 |
| WDDM paging threshold, idle and loaded | `day-one` | The default 512K profile and 1M in VRAM; technique 15 |
| Nontemporal state step and the policy bits; expert address phases; IU4 nibble pairing; `HW_REG_HW_ID1` values; whether `s_getreg`, `s_setprio` and `fdot2` are builtins | `day-one`, CI | Techniques 10, 20, 13, 6, 8 and 16 |
| Overlap of the exact top 512 with the reference's bin rule; KV-group union size; tensor bytes by class and type | `offline` | The [Call] of spec section 1.5; technique 21; rule K11 |
| Anchor hit rate; shortlist coverage; union-priced tree gain and measured U; PQ candidate fraction; IQ3_XXS entropy and the share of magnitude 62 | `offline` | Techniques 17, 19, 5, 18; Qwen #4; U for every round figure |

## Known limits

- CI has no AMD GPU. Tasks 27 to 46 prove compilation, argument handling and zero scratch; the device results are first known at home.
- The simulated trees in the analysers ignore suffix grafts, so the runs use `dflash2` mode, where there are none. In `hybrid` mode the gain applies to the drafted rounds only.
- R11c's drifting queries are synthetic; its rate is not a prediction for real keys. It tests the exact top-512 rule, which is the fast path's rule (spec section 1.5).
- R1m measures with the device's `wall_clock64()`, read at each poll, so a wait is resolved to one poll gap. Its gathers are spread evenly over the table; the engine's rows are hashed, so that is right for new n-grams and pessimistic for repeated ones. The 8 GiB it holds back and the 110 us cover are assumptions, printed in the result. Without `--table` it uses 1 GiB of anonymous memory, which pages less than the real table; `table_kind` says which ran.
- R12 cannot choose which WGP runs a workgroup. Its second-touch result is "another workgroup", not "another WGP".
- The parent rule, the `AMD_CAPS` line and the flag refusals are tested in CI. The records the engine writes (`tree.jsonl`, `rr_hit`, the prefill head rows, `ex`, the indexer dumps) are first produced at home; the home runs fail or report `no_data` when one is absent or does not replay, and never a `keep`.
- `caps` proves a binary knows a flag or a check, not that it is the newest build. `env.json` still records each binary's hash.
- The chat round count is an estimate from R9's thresholds. If the answers stop early the chat verdict is `no_data`; the run's verdict is the code one.
- `probes.json` may come from the Linux build when the Windows SDK has no disassembler; `source` says which. Pair counts feed no verdict. `nt_bits` does: an empty list from the Linux build drops technique 10 for the Windows binary too, on the assumption that both compilers lower the builtin alike.
- `dot2` and `cgemm` run on a slab of uniform random bytes, not on real weights. Random index bytes are the hard case for the grid lookup; real weights may decode a little faster. `offline`'s entropy result shows how far real indices are from uniform.
- `cgemm` is three kernels written for a measurement. A rate under the bar says these kernels are too slow, not that none can be faster. A `short` or `stop` label therefore goes to the owner with the kernels' VGPR counts, not as a final answer. Its 78.7 TFLOPS line assumes 15% of prefill time outside GEMMs; nothing has measured that share.
- `handoff` can only show staleness that happens within 10^7 hand-offs. Zero stale reads behind an acquire is evidence; the reason to trust it is the compiled invalidates, which CI checks. Rule K7 keeps a debug mode with per-word atomics. If the control reads no stale word the test is blind and gives no verdict.
- `paging` goes past the VRAM reserve by design and may slow the desktop for a few seconds. It never changes a driver or registry setting. Off Windows it has no DXGI numbers.
- `pq_fraction` uses random codebooks and a sample of groups, so it overstates the surviving fraction.
- `shortlist_coverage` needs the top 64 per verify node in the step trace. The engine writes one row per node (`csrc/engine_iq.cu:836-848`); a record with fewer rows gives `no_data`.
- `union_sim` prices nodes with predicted experts and a linear time model (0.055 ms per distinct expert per layer). It ranks ideas; it does not predict tok/s.
- Mythos's reading of LLVM (the dot2acc VOPD component, `fdot2` under dot10-insts) was not checked again here. Task 36's build answers it.
- `primeq` covers 1,048,576 outputs in 8 input classes. Zero differing bits is evidence, not proof, so the int8 form's default primitives stay the integer ones.
- `hwid` uses register id 23 from memory of LLVM. `probes.json`'s `hwid_reg` confirms or refutes it at build time. The bit layout is not known here and is read from the report.
- `paging`'s two bars are the memory plan's high figures. A `drop` is re-read against the VRAM the AMD build prints at load.
- That `__has_builtin` is 0 in HIP's host pass, that `K32GetProcessMemoryInfo` needs no extra library, that `#pragma comment(lib, "dxgi")` is honoured by the SDK's clang, and that `hipDeviceProp_t` carries `luid` are from memory. The Windows CI build answers all four.

## Review dispositions

Gemini's review of 2026-12-15 (3 critical, 6 important, 5 minor) was checked against the code. All 14 findings are real and are fixed in the tasks above; none is rejected whole. Two claims inside them are narrower than stated:

- Tree parents (critical 1): "linear rounds never copy `d_tree_spec` into `h_tree_pin`" holds only with the tree off (`csrc/engine_iq.cu:4084-4099`, `:4163-4165`). A tree-active round that comes out linear does copy it (`:3629`, `:3640`, `:4107`, `:4140`). The fix reads `h_tree_pin` on `tree` rounds only, so it does not depend on which.
- R12 first read (minor 13): that a buffer of 96 MiB or less is "already warm in the Infinity Cache" after its fill is not established; whether compute loads are served from that cache is what part 1 measures (`docs/superpowers/specs/2026-12-15-amd-novel-techniques.md:68`, `:83`). The eviction pass is added all the same, since the L2 part of the claim is enough.

Revision 2 of this plan (2026-12-15) was written while the Gemini re-check of the first revision was still queued. Its findings on Tasks 24 to 30 and 33, if any, are fixed on the built code and noted here when they arrive. Tasks 30a to 45 have not been reviewed yet.

### Revision 3: Neon's review of plan revision 2

Neon had no code access and was sent the Phase 0-1 plan in place of the techniques document and `AGENTS.md`. Each finding was checked against the code. Fixed in the tasks above and not listed here: the two-pass builtin probes, the hand-off acknowledgement and its control mode, grids from the occupancy query, the IU4 probe, the `nt_policy` syntax, the Windows calls, the LUID match, R1m's serial loads and lifecycle, every underspecified size, order and formula in Tasks 31, 32, 36, 37, 39, 41 and 42, the `gemm_credible` dead logic, R1m's 50 ms term, the R12 and `hwid` ordering, the `offline` chat mode and prompt length, the probes artifact on Windows, the paging false keep and false kill, the symmetric phase spread, and Task 38.

Rejected or narrowed:

- **"C2, C3, C5, C20 and C26 to C29 are unassigned":** wrong. Revision 2 had them in Tasks 31, 32, 43 and 44, 30a, and 44. Neon did not have the spec that numbers them. C6, C7 and C12 were right; the table before "Measurements" now places every collector.
- **T44, "coverage omits the bonus token":** wrong. The bonus token is the target's own output after the last accepted node (`csrc/engine_iq.cu:4187-4213`); the draft head never has to propose it.
- **T44, "one top-64 row per step instead of n":** wrong. `amd_record` copies `n` rows (`csrc/engine_iq.cu:836-848`) and the built analyser reads rows.
- **T43, "QSA layers 0 and 9 should name QSA indices", "`<pos>` is ambiguous", "the slots must be transposed":** settled by the built code, not by a fix: `amd_idx_layer` tests the QSA index, the file name carries the threshold and the JSON the real position, and `q4amd::tree_experts` transposes (`csrc/engine_iq.cu` and `csrc/amd/snap_trace.hpp` on `amd/p1b-t43`).
- **T43, "prefill chunks give 0.5 to 2 GiB":** too high. 2,048 x 16,384 x 4 B is 134 MB; 1,024 x 61,440 x 4 B is 252 MB. The analysers now read one query row at a time all the same.
- **T32, "uniform gathers are a false kill":** partly wrong. PLE rows are a hash of the token and its two predecessors modulo the table size (`csrc/ple_table_iq.hpp:208-232`), so new n-grams do land anywhere. The false keep, standby memory, is real and fixed with `--hold-mib` and the prefetch.
- **T30a, "1.15x is a 13% time cut, not 15%":** the bar is a rate, and 1.15x the rate is 15% faster. Text unchanged.
- **T29 and T33, "N5 only in nospec may miss drafter state":** checked before (Task 29's report): the drafter's taps end at layer 36 (`csrc/model_format_iq.hpp:160`) and nothing persistent reads layer 39's output. No change.
- **T36, "`__has_builtin` is 0 in the host pass":** accepted on reasoning, not shown here. The built selftest already calls amdgcn builtins inside kernels with no guard and builds in both passes (`csrc/amd/selftest_amd.cpp:163`, `:188` on `amd/p1b`), so only `__has_builtin` itself is in doubt. The device-word probe is right under either answer.
- **T35, "testing every finite FP16 d overflows":** already handled as built; the test prints an overflow count. `dot2acc_split`'s order is recorded as built.

Neon's section 6, claims it could not check, against the code:

| Claim | Result |
|---|---|
| Engine line references; `kernels_iq_sm86.cuh:4273` | The selector is at `:4273`. The references used by this revision were re-read |
| The IQ3 scale formula | `dw = d * (0.5f + ls) * 0.5f` (`csrc/ggml_iq_common.cuh:519`) |
| Whether the indexer materialises the score matrix | Yes: `k_qsa_topk_512grp_iq` reads `scores[B][stride]` (`csrc/kernels_iq_sm86.cuh:2090`) |
| Whether verify emits n top-64 rows | Yes, under `--trace` (`csrc/engine_iq.cu:836-848`, `:4437-4449`) |
| Whether dflash2 prefill reads layer 39 | No reader found; taps end at 36 |
| The `tape.hpp` commits on `amd/p1b` | `32c69e1` and `21e2ef1` are both there |
| `r5`'s field names | `tflops_wmma_f16_reg_c16` exists (`live_cols`, `csrc/amd/selftest_amd.cpp:1112-1135`) |
| `_target` reads `metrics` | Yes (`tools/amd/run.py:576-580`) |
| Whether the build flags match | Yes: `amd.yml:123` and `:205` equal `AGENTS.md` build command 6 |
| Whether the 4-bit trunk has IQ3_XXS tensors | Not shown. The pack log names only the dense types. `iq3_entropy` gives `no_data` on a file without them; the `iq3_gguf` config key points it at the mixed track |
