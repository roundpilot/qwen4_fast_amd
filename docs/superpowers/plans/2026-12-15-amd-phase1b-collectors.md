# qwen4_fast on RX 7900 XTX: Phase 1b Data Collectors Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the collectors and analysers that let one more home session on the RX 7900 XTX decide which new techniques go into the Phase 2 plan, and whether exact prefill at the 4090 floor stays a goal.

**Revision 2 of this plan, 2026-12-15.** It follows revision 3 of the techniques document.

| Tasks | State |
|---|---|
| 24 to 30, 33 | Built. Green together on branch `amd/p1b` (CI run 49579786112). Their text below is unchanged, as built |
| 30a | New. A fix on the built Task 30: the N4 speed bar |
| 31, 32 | Not started. Rewritten below to the stronger designs |
| 34 to 45 | New. Revision 3's collectors that need no model, two engine dump flags, the offline analysers and two home runs |

The ledger is `.superpowers/sdd/2026-12-15-amd-phase1b-collectors/progress.md`. Its rulings hold here: the device-time wait rule (commit `32c69e1`), `req_seq` published by a release store (fix `21e2ef1`), no timing from a `--trace-router` run, the N5 snapshot at the full prompt length.

**Architecture:** Addendum to the Phase 0-1 plan; tasks continue at 24. Three kinds of collector: engine log flags inside `#ifdef Q4_AMD_HIP`, model-free checks added to `selftest_amd`, and stdlib Python analysers. Four `tools/amd/run.py` subcommands (`tree-log`, `experiments`, `day-one`, `offline`) run them, one command and one directory each. From Task 34 on, each new selftest check lives in its own header, so the checks can be built side by side. No fast-path kernel is built here.

**Tech Stack:** C++17, HIP (ROCm 7.x, gfx1100), Python 3.13 stdlib, GitHub Actions (`amd.yml`).

**Spec:** `docs/superpowers/specs/2026-12-15-amd-novel-techniques.md`, revision 3 (section 7 lists the collectors C1 to C30; section 3 gives each technique's home check; section 3A the design rules K1 to K9; section 6 the day-one tests). Parent: `docs/superpowers/specs/2026-12-14-amd-7900xtx-port-design.md` (Goal 0 is the RTX 4090 floor). LiteTree: `docs/superpowers/research/2026-12-15-solospec-notes.md`. Formats and tools: `docs/superpowers/plans/2026-12-14-amd-7900xtx-phase0-1.md`, section "Shared formats". Repo rules: `AGENTS.md` section 7.

## Where each step is verified

- **local**: this laptop. `python -m unittest tests.<module> -v`. It can compile host C++ but cannot run the built program, so C++ is never verified here.
- **CI**: `.github/workflows/amd.yml` on branch `amd/7900xtx-design` of `origin`. `host-cpp` builds and runs every `tests/amd/test_*.cpp` on g++ and cl (new files are picked up by the glob); `hip-selftest` builds `selftest_amd` and enforces zero scratch; `hip-linux` builds the engine and runs `tests/amd/test_engine_flags.sh`.
- **home**: the owner runs one command and sends the directory back.

Before the first push of this addendum, ask the owner whether the Phase 1 word for pushing `amd/7900xtx-design` to `origin` still stands. Never push to `main`.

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
7. A builtin is missing in the HIP SDK's clang (`__builtin_amdgcn_fdot2`, `__builtin_amdgcn_s_getreg`): the check still builds, prints `has_builtin: false` with `pass: true`, and its verdict is `drop`. No assembly fallback. Tasks 36 and 42.
8. The `paging` sweep makes the desktop slow or runs a kernel long: each timed kernel reads 64 MiB, the sweep stops at the first slow slab, a failed allocation or a budget overrun, and frees everything. Task 40.
9. A stub left unfilled reaches home: a stub prints `pass: false` with `not built`, so its verdict is `no_data`, never `keep`. Task 34.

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
| `csrc/amd/selftest_amd.cpp` | table-driven check list; `meets_15pct` in `r5n`; `meets_105tflops` in `r5` | 34, 30a |
| `csrc/amd/checks_r12.hpp`, `checks_r1m.hpp` | checks `r12`, `r1m` | 31, 32 |
| `csrc/amd/checks_dot2.hpp`, `checks_cgemm.hpp`, `checks_coissue.hpp`, `checks_handoff.hpp`, `checks_stream.hpp`, `checks_probe.hpp`, `checks_paging.hpp` | checks `dot2`, `cgemm`, `coissue`, `handoff`, `ntload` and `phase`, `iu4ord` and `hwid`, `paging` | 36 to 42 |
| `csrc/amd/arith_host.hpp`, `tests/amd/test_iq3_exact.cpp` | IQ3_XXS integer forms and the FP16 exactness test | 35 |
| `tools/amd/probe_report.py`, `.github/workflows/amd.yml` | disassembly counts into `probes.json`, shipped with the executables | 36 |
| `csrc/engine_iq.cu`, `csrc/amd/snap_trace.hpp` | `--trace-tree-experts`, `--dump-idx` (AMD build only) | 43 |
| `tools/amd/offline.py` | five offline analysers | 44 |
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

**Revision 3 checks** (Task 34 on): `--list` prints `r0 r1 r1b r1m r2 r3a r3b r4 r5 r5n r11 r11c r12 dot2 cgemm coissue handoff ntload phase iu4ord hwid paging`. Every target is a boolean named `meets_*` inside `metrics`. A check whose builtin is missing prints `"has_builtin": false` in `metrics` with `pass: true`.

**Probe file**: `probes.json`, written in CI by `tools/amd/probe_report.py` from the disassembly of the selftest's device code and shipped beside the executables:

```json
{"source": "windows", "dual_dot2acc": 12, "dot2acc": 0, "vopd_cgemm": 31, "nt_policy": "th:TH_LOAD_NT", "kernels": {"k_amd_dot2_stream": {"dual_dot2acc": 12}}}
```

`source` is `windows` when the Windows job could disassemble its own build, else `linux`. `nt_policy` is the cache-policy operand of the load in `k_amd_nt_stream`, or `none`. A count is a compile fact, not a performance result.

**Per-node experts**: with `--trace-tree-experts`, each `tree` and `linear` record of `tree.jsonl` adds `"ex": [n x 40 x 8 ints]`: node i, layer L, router slot j at index `(i * 40 + L) * 8 + j`. `lookup` records carry no `ex`.

**Indexer dump**: `--dump-idx <dir>` writes, for QSA layers 0 and 9, at the first step at or after each position in `--dump-idx-at` (default `65536,262144`), one pair of files `idx_q<layer>_p<pos>.json` and `.bin`. The JSON holds `groups`, `queries`, `pos` and the byte offset and length of each section; the `.bin` holds, in order: keys `int8[groups][128]`, key scales `float32[groups]`, queries `int8[queries][4][128]`, query scales `float32[queries][4]`, scores `float32[queries][groups]`, selected groups `int32[queries][512]`. All little-endian.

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
- `r5` `metrics` gains `meets_105tflops`: `tflops_wmma_f16_reg_c16 >= 105`. `r5`'s pass rule does not change. This is the first day-one test (spec section 6); Task 45 reads it.
- `run.py`: the `n4` entry of `_TARGETS` reads `meets_15pct`. A selftest line without it gives `no_data` with the error `no meets_15pct`, as `_target` already does.
- The pass rules of `r5n` and `r5` are not touched.

- [ ] **Step 1: Write the failing tests.** In `tests/test_amd_run_subcommands.py`: `test_experiments_n4_reads_meets_15pct` (double prints `meets_1p6x: false, meets_15pct: true`, verdict `keep`); `test_experiments_n4_old_selftest_is_no_data` (no `meets_15pct`, verdict `no_data`). Update the doubles of `test_experiments_records_checks_and_verdicts` and `test_experiments_missed_targets_are_drops` to print `meets_15pct`.
- [ ] **Step 2: Run** `python -m unittest tests.test_amd_run_subcommands -v` (local). Expected: the two new tests FAIL.
- [ ] **Step 3: Implement** the three one-line changes.
- [ ] **Step 4: Run** `python -m unittest discover -s tests -v` (local). Expected: all OK.
- [ ] **Step 5: Commit and push** `git commit -m "Judge the nibble-column check at 15 percent on streamed data"`. Verify (CI): all jobs green.

### Task 31: Selftest check R12, cross-workgroup second touch and the load-ahead tape (CI, then home)

Rewritten. The first design copied 60 KiB into LDS; at 192 resident workgroups each gets at most 32 KiB, so that copy halves occupancy and measures the wrong machine. Its second-touch part read a buffer twice from the same launch, which shows a WGP's own caches, not a shared one. This design follows Neon's review.

**Files:**
- Create: `csrc/amd/checks_r12.hpp` (the stub of Task 34 is replaced)
- Test: `tests/amd/test_selftest_cli.sh` (one line)

**Interfaces:**
- Consumes: `load_claim`, `r12_wide`, `r12_narrow`, `tape_claim`, `tape_wait` (with R1b's `stall_ticks`, 20 ms of device time; never a poll count), `tape_publish`, `DeviceAtomics`, the selftest helpers (`DMem`, `timed`, `fill`, `download`, `Fail`), `wall_clock64()` and `hipDeviceAttributeWallClockRate` as R1b uses them.
- Device sizes are local to this header. Task 26's `R12_TASK_WORDS` (60 KiB) and `R12_WIDE_TASKS` stay for the host test and are not used on the device: `R12D_TASK_WORDS = 7168` (28 KiB), `R12D_WIDE_TASKS = 672` (18.4 MiB per wide stage), `R12D_PAIRS = 64`.
- Memory: read free VRAM first, as R5 does. Part 1 needs 96 MiB + 512 MiB + 512 MiB; part 2 needs 1.2 GiB plus the tape arrays. Part 1 is freed before part 2. When either does not fit in free minus 1,024 MiB the check fails with `not enough free VRAM` in `note` and allocates nothing.
- **Part 1, second touch across workgroups, one dispatch.** `k_amd_touch_read(buf, n, evict, traffic, mode, flags, out)`, launched once per case with `x.cus * 4` workgroups.
  - Roles by workgroup index: index 0 mod 4 is a toucher, 1 mod 4 a reader, 2 and 3 mod 4 run traffic or exit.
  - Touchers read the whole buffer with a stream sum, then set a ready word with a device-scope release store.
  - Readers wait on the ready word (`tape_wait`'s rule, 20 ms), then read the same buffer and write their own device time for the read, from `wall_clock64()`.
  - Traffic workgroups, when on, stream a 512 MiB buffer for as long as the readers run. This stands for the KV and state reads of a real step.
  - Cases, per size of 4, 16, 64 and 96 MiB: cold (touchers idle), touched, touched under traffic. Before each case an untimed launch streams the 512 MiB eviction buffer.
  - HIP gives no control over which WGP runs a workgroup. The check cannot place touchers on WGPs 0 to 23. It reports `placement: "unknown"`, or the WGP split when `hwid` (Task 42) found the builtin.
  - `metrics`: `gbps_cold_<mib>`, `gbps_touched_<mib>`, `gbps_touched_traffic_<mib>`, `touch_ratio_<mib>` (touched under traffic over cold), `meets_touch_1p3x` (`touch_ratio_16 >= 1.3`), `evict_mib`, `placement`.
- **Part 2, the load-ahead tape at real occupancy.** `k_amd_tape_load(..., int mode)`, one launch per tape, `x.cus * 4` workgroups, on a 1.2 GiB weight buffer.
  - The LDS array is 28 KiB and is declared in every mode, so occupancy is equal. The spill report's VGPR count for this kernel must be 96 or less; CI prints it.
  - Mode 0: a waiting workgroup polls. Mode 1 (own tile): it copies its claimed task's 28 KiB into LDS and computes from there. Mode 2 (touch): mode 1, and while its dependency is not ready it takes LOAD tasks through `load_claim` and reads their bytes. A workgroup that gets no LOAD goes back to polling; it never blocks on one.
  - Each workgroup adds its wait at the narrow-stage barrier (device ticks) to a per-mode sum: the barrier latency Neon asks for.
  - `narrow_iters` is calibrated so a narrow stage takes about 20 us. 20 launches per mode, median. Every launch is far under 250 ms; the check fails if one exceeds it.
  - `metrics`: `lds_kib` (28), `workgroups`, `narrow_us`, `ms_off`, `ms_lds`, `ms_touch`, `saving_pct_lds`, `saving_pct_touch`, `barrier_us_off`, `barrier_us_lds`, `barrier_us_touch`, `meets_25pct` (`max(saving_pct_lds, saving_pct_touch) >= 25`), `outputs_equal`, `aborts`.
- Pass: part 1's sums equal the host sum in every case; part 2's outputs are equal across the three modes, wide stages 1 and 3 equal the host's `r12_wide` values, zero aborts. No rate, time or `meets_*` is in the pass expression.
- `meets_25pct` and `meets_touch_1p3x` are inside `metrics`. Task 33's `n1_tape` verdict reads `meets_25pct` there.

- [ ] **Step 1: Write the failing test.** Task 34's CLI loop already expects a refused line for `r12` with no device and `not built` from the stub. Add to `test_selftest_cli.sh` one line: the `r12` line no longer contains `not built`.
- [ ] **Step 2: Commit and push** `git commit -m "Add failing R12 CLI test"`. Verify (CI): `hip-selftest` red.
- [ ] **Step 3: Implement** the header.
- [ ] **Step 4: Commit and push** `git commit -m "Add cross-workgroup second-touch and load-ahead tape check R12"`. Verify (CI): all jobs green; `k_amd_touch_read` and `k_amd_tape_load` have zero scratch; the VGPR count of `k_amd_tape_load` is in the report and is 96 or less.

### Task 32: Selftest check R1m, the tape with a host mailbox on a real table (CI, then home)

Rewritten. The first design served the reply from a formula with nothing behind it, so the host answered in well under a microsecond and the wait said nothing about a real gather. It also had one workgroup check the reply. This design follows Neon's review and the ledger's carry lines.

**Files:**
- Create: `csrc/amd/checks_r1m.hpp` (the stub of Task 34 is replaced)
- Test: `tests/amd/test_selftest_cli.sh` (three lines)

**Interfaces:**
- Consumes: Task 26's mailbox as built, unchanged: `Mailbox`, `mbox_post` (release store of `req_seq`; the device never does a read-modify-write on mapped host memory), `mbox_wait`, `mbox_bad`, `mbox_serve`, `mbox_word`, `DeviceSysAtomics`; R1b's tape, expected checksums and host loop; `hipHostMalloc` with the mapped flag, as R3a uses it.
- `r1m --minutes N [--table FILE | --table-mib M] [--workgroups a,b,c]`. Task 34 parses the two table options.
- **The host table.** With `--table FILE` the check maps that file read-only and unpinned (`CreateFileMapping` and `MapViewOfFile` on Windows, `mmap` elsewhere). `run.py` passes the PLE GGUF, 10.73 GiB. Without it the check allocates `--table-mib` MiB (default 1024) of ordinary pageable memory and fills it once. The table is never page-locked and never mapped to the device. `metrics` records `table_kind` (`file` or `anon`) and `table_mib`.
- **The host thread.** It spins on its own core at raised priority, set through `SetThreadPriority` only. For each request it reads the 8 ids, gathers 128 rows of 72 B at offsets derived from the ids and the sequence number (a 64-bit mix, so they are spread over the whole table), folds them into a checksum it keeps, and then calls `mbox_serve`. The gather is the cost being measured. It times each gather and counts page faults over the soak (`GetProcessMemoryInfo`, or `getrusage` elsewhere).
- **The device side.** `k_amd_tape_mbox`: R1b's tape with three additions.
  - Task 0 of stage 0 calls `mbox_post`.
  - Task 0 of stage 15 is the only poller. It calls `mbox_wait` at system scope with the launch's sequence number, then `mbox_bad`, then copies the 2,304 reply words to a device buffer that has the same address in every launch, and publishes the stage. The 2,312 system-scope loads of `mbox_bad` are outside `wait_ticks`.
  - Every task of stage 16, so every workgroup, reads that device copy with device-scope loads, folds it, and compares the fold with the fold of `mbox_word` for this launch's sequence number. A mismatch adds 1 to `copy_bad`. The reply changes with every launch and the address does not: this is the stale-read case.
  - The reply is checked, not mixed into the stage data, so `r1b_expected_checksum` still applies. `k_amd_tape_step` is not edited.
- One request is outstanding at a time: one launch posts one request. `mbox_serve` assumes that.
- The `Mailbox` lives in mapped host memory; if that allocation or the table mapping fails the check fails with the reason in `note`.
- `mbox_wait` gets R1b's `stall_ticks`: 20 ms of device time without `rep_seq` moving, with the per-poll cap of commit `32c69e1`. That bound is 200 times the target and is not derived from it. A slow reply is measured, not aborted.
- `metrics`: R1b's (with `wall_clock_khz`), plus `mbox_bad`, `copy_bad`, `wait_us` (median), `wait_us_p99`, `wait_us_p999`, `wait_us_max`, `gather_us` (median), `gather_us_p99`, `gather_us_p999`, `page_faults`, `launches`, `table_kind`, `table_mib`, `meets_100us`. `meets_100us` is true when `wait_us_p99 <= 100` and `wait_us_p999 <= 120`: the plan's rule and Neon's together. It is inside `metrics`; Task 33's `n2` verdict reads it there.
- Pass: R1b's rule (any abort fails it), `mbox_bad == 0` and `copy_bad == 0`. No term in any wait or gather time. The check fails with a note when the clock rate is missing, as R1b does.
- The mechanism that keeps the device from reading a stale `rep_seq` and a stale copy is stated in one comment line each and in the commit message.

- [ ] **Step 1: Write the failing test** in `test_selftest_cli.sh`: `--check r1m --minutes 0` exits 2 with the existing `--minutes` message; `--check r1m --minutes 1 --table /nonexistent` with no device prints a refused line and does not create the file; the `r1m` line no longer contains `not built`. In review, confirm the pass expression has no time in it.
- [ ] **Step 2: Commit and push** `git commit -m "Add failing R1m CLI test"`. Verify (CI): `hip-selftest` red.
- [ ] **Step 3: Implement** the header.
- [ ] **Step 4: Commit and push** `git commit -m "Add persistent-kernel mailbox check R1m on a host table"`. Verify (CI): all jobs green; `k_amd_tape_mbox` has zero scratch.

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

### Task 36: Selftest check `dot2`, and the probe report (CI, then home)

Spec: technique 16, collector C19. Mythos's dot2acc pairing and rate check.

**Files:**
- Modify: `csrc/amd/checks_dot2.hpp` (replaces the stub)
- Create: `tools/amd/probe_report.py`, `tests/test_amd_probe_report.py`
- Modify: `.github/workflows/amd.yml` (one step in `hip-selftest`, one in `hip-windows`)

**Interfaces:**
- Consumes: `iq3_unpack`, `iq3_dot_int8`, `dot2acc_single`, `dot2acc_split` (Task 35); the tile layout of `k_amd_wmma_iu8_stream` for the comparison kernel.
- The header tests `__has_builtin(__builtin_amdgcn_fdot2)`. Without it the check prints `has_builtin: false`, `pass: true`, and builds no kernel. No assembly.
- `k_amd_dot2_stream<C>` for C = 1, 2, 4, 8 token columns: reads a 256 MiB slab of IQ3_XXS blocks (filled by pattern, as `fill` does), decodes each sub-block's 32 integer weights into registers, and runs one `__builtin_amdgcn_fdot2` chain per token column. Two chains are written side by side in the loop body, with no data dependence between them, so the compiler may pair them. Operands are rule K1's int8 form: integer weights and int8 activations as FP16 values. The sub-block scale is applied after the chain.
- `k_amd_iq3_iu8_stream<C>` for C = 4, 8: the same slab and decode, products on IU8 WMMA tiles with C live columns.
- `metrics`: `has_builtin`, `tmacs_dot2_c1/c2/c4/c8` and `tmacs_iu8_c4/c8` (useful T MAC/s: live columns only, median of 3), `gbps_dot2_c4`, `meets_10p5` (`tmacs_dot2_c4 >= 10.5`), `beats_iu8_c4`, `ints_equal`, `round_model` (`single`, `split` or `other`: an untimed launch with non-integer FP16 inputs compared with the two host models).
- Pass: every kernel's first 2,048 rows equal `iq3_dot_int8` on the host, bit for bit. Under rule K1 both primitives must give the same bits; `ints_equal` is that comparison between the dot2 and the IU8 kernel.
- `tools/amd/probe_report.py`: `count(disasm_text) -> dict` and a CLI `python -m tools.amd.probe_report DISASM --source linux|windows --out probes.json`. It counts `v_dual_dot2acc_f32_f16` and `v_dot2acc_f32_f16` in kernels named `k_amd_dot2_*`, every `v_dual_*` in `k_amd_cgemm_*`, and reads the cache-policy operand of the first load in `k_amd_nt_stream`. A kernel that is absent gives `null`, not 0.
- Workflow: in `hip-selftest`, after the tape disassembly step, disassemble the whole object with the same `llvm-objdump` flags, run the CLI, and upload `probes.json` with the spill report. In `hip-windows`, when the SDK ships `llvm-objdump`, do the same on the Windows object and put `probes.json` in `build/amd`; when it does not, the Linux file is copied there with `source` left as `linux`. Neither step fails on a count of zero.

- [ ] **Step 1: Write the failing tests.** `tests/test_amd_probe_report.py`, on a fixture disassembly in the test:

```python
def test_counts_dual_dot2acc_per_kernel(self):
def test_absent_kernel_is_null_not_zero(self):
def test_reads_nontemporal_policy_operand(self):
def test_cli_writes_source(self):
```

`test_selftest_cli.sh`: the `dot2` line no longer says `not built`.
- [ ] **Step 2: Run** `python -m unittest tests.test_amd_probe_report -v` (local). Expected: FAIL, module missing.
- [ ] **Step 3: Implement** the script, the header and the workflow steps.
- [ ] **Step 4: Commit and push** `git commit -m "Add the dot2acc few-column check and the probe report"`. Verify (CI): all jobs green; the kernels have zero scratch; `probes.json` is in the artifact. Read `dual_dot2acc` in it. Zero means the compiler did not pair. That is the kill result for technique 16 and is reported to the owner at once, before any home run.

### Task 37: Selftest check `cgemm`, the compressed-operand IQ3_XXS GEMM (CI, then home)

Spec: rule K2, collectors C21 and C23 (card part). One check answers Mythos's 75 TFLOPS line and Qwen's 34 T MAC/s line.

**Files:**
- Modify: `csrc/amd/checks_cgemm.hpp` (replaces the stub)

**Interfaces:**
- Consumes: `iq3_unpack`, `iq3_dot_folded`, `iq3_dot_f64` (Task 35); R5's FP16 WMMA tile helpers.
- `k_amd_cgemm_iq3`: a GEMM of N = 2,048 output rows and K = 2,048, on 256 tokens per launch.
  - Weights: a 256 MiB slab of IQ3_XXS blocks, decoded straight into the WMMA operand registers as rule K1's folded FP16 operands. Nothing expanded is written to memory.
  - Activations: 16 tokens x 256 columns of FP16 held in LDS per pass (8 KiB), gathered through a token index list, as rule K4 asks.
  - `d / 4` is applied once per 256 columns, in registers.
  - LDS at most 28 KiB; 96 VGPRs or fewer, checked in the spill report.
- The grid is sized so one launch stays under 100 ms at 20 TFLOPS. The check fails if a launch exceeds 250 ms.
- Two data sets. Timed and checked: integer-valued activations of size at most 15, so every 256-column sum is under 2^24 and exact in any order. Untimed: random FP16 activations, compared with `iq3_dot_f64`.
- `metrics`: `tflops_cgemm`, `tmacs_cgemm` (half of it), `gbps_weights`, `meets_75tflops` (`tflops_cgemm >= 75`), `meets_34tmacs` (`tmacs_cgemm >= 34`), `card_rel_err_max` and `card_rel_err_mean` (the untimed run against float64), `host_rel_err_mean` (`iq3_dot_folded` against float64 on the same rows), `lds_kib`.
- Pass: the timed run's outputs equal `iq3_dot_folded` on the host, bit for bit, on the first 2,048 outputs. No rate in the pass expression.

- [ ] **Step 1: Write the failing test**: the `cgemm` line no longer says `not built`.
- [ ] **Step 2: Commit and push** `git commit -m "Add failing compressed-operand GEMM test"`. Verify (CI): `hip-selftest` red.
- [ ] **Step 3: Implement** the header.
- [ ] **Step 4: Commit and push** `git commit -m "Add the compressed-operand IQ3_XXS GEMM rate check"`. Verify (CI): all jobs green; `k_amd_cgemm_iq3` has zero scratch and 96 VGPRs or fewer.

### Task 38: Selftest check `coissue`, VALU beside WMMA (CI, then home)

Spec: collector C24, GLM T1. Expected to fail at home. Built because one kernel settles it.

**Files:**
- Modify: `csrc/amd/checks_coissue.hpp` (replaces the stub)

**Interfaces:**
- `k_amd_coissue(int iters, int mode, float* out)`, register-only, `x.cus * 4` workgroups of 256 threads. Mode 0: every wave runs R5's FP16 WMMA loop. Mode 1: every wave runs an FP32 multiply-add dot loop of the same length. Mode 2: in each workgroup 6 waves run WMMA and 2 run the multiply-add loop, in one dispatch.
- `metrics`: `tmacs_wmma`, `tmacs_valu`, `tmacs_mixed` (all MACs of mode 2 over its time), `mixed_over_wmma`, `meets_71` (`tmacs_mixed >= 71`).
- Pass: each mode's outputs equal the host's values for its loop.

- [ ] **Step 1: Write the failing test**: the `coissue` line no longer says `not built`.
- [ ] **Step 2: Commit and push** `git commit -m "Add failing co-issue test"`. Verify (CI): `hip-selftest` red.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Commit and push** `git commit -m "Add the VALU beside WMMA co-issue check"`. Verify (CI): all jobs green; zero scratch.

### Task 39: Selftest check `handoff`, publish-once stale reads (CI, then home)

Spec: rule K7, collector C22, Mythos #3.

**Files:**
- Modify: `csrc/amd/checks_handoff.hpp` (replaces the stub)

**Interfaces:**
- Consumes: `DeviceAtomics`, the wait rule of `tape_wait` with R1b's `stall_ticks`.
- `k_amd_handoff(blocks, ring, ready, mode, rounds, out)`, `x.cus * 4` workgroups in pairs: workgroup 2p writes, workgroup 2p + 1 reads.
  - Per handoff the writer fills a 4 KiB block with words that mix the pair, the round and a launch number, then bumps the pair's ready counter with a device-scope release store. The reader waits for the counter, reads the block and counts words that are not this round's.
  - Mode 0, in place, atomic: one block per pair, every word read with a device-scope load. Mode 1, in place, plain: the same block, plain loads. Mode 2, fresh, plain: each round uses the next block of a ring; no block is read twice in one launch.
  - The ring is used again by the next launch with a new launch number. A line that stays stale across launches shows up as the last launch's words.
- 10^7 handoffs per mode, split over launches of at most 100 ms each. Before each timed set the readers read the whole ring once, so every line has been in their caches.
- `metrics`: `handoffs`, `stale_inplace_atomic`, `stale_inplace_plain`, `stale_fresh_plain`, `gbps_atomic`, `gbps_plain`, `fresh_clean` (`stale_fresh_plain == 0`), `meets_1p5x` (`gbps_plain >= 1.5 * gbps_atomic`), `aborts`.
- Pass: `stale_inplace_atomic == 0` and zero aborts. Stale counts in the two plain modes are results, not failures. `stale_inplace_plain > 0` is the expected proof that the test can see staleness; when it is 0 the result notes that the test may be blind.

- [ ] **Step 1: Write the failing test**: the `handoff` line no longer says `not built`.
- [ ] **Step 2: Commit and push** `git commit -m "Add failing handoff test"`. Verify (CI): `hip-selftest` red.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Commit and push** `git commit -m "Add the publish-once handoff stale-read check"`. Verify (CI): all jobs green; zero scratch.

### Task 40: Selftest check `paging`, the WDDM paging threshold (CI, then home)

Spec: section 5, collector C4b. The one check allowed past the VRAM reserve. It changes no setting. It only allocates, reads and frees.

**Files:**
- Modify: `csrc/amd/checks_paging.hpp` (replaces the stub)

**Interfaces:**
- Runs only with `--allow-overcommit`. It sweeps from `--paging-from-mib` to `--paging-to-mib`. Task 34 parses all three.
- It allocates 256 MiB slabs until the card's total usage reaches the start, then one slab per step. Total usage is the card's total minus free, from `hipMemGetInfo`, so it counts what other programs hold.
- At each step: fill the new slab; time a stream sum over the first 64 MiB of the first slab and of the newest slab (two launches, each under 250 ms even at 1 GB/s); record both rates. On Windows, record the DXGI local budget and current usage through `IDXGIAdapter3::QueryVideoMemoryInfo` for the adapter whose name matches the HIP device; elsewhere `null`. This is a read-only query.
- It stops at the first of: an allocation fails; either slab's rate is under 90% of its rate at the first step; DXGI usage exceeds DXGI budget; the end is reached. Then it frees every slab.
- `threshold_mib` is the total at the last step before the stop. `metrics`: `threshold_mib`, `stop_reason` (`alloc_failed`, `rate_drop`, `over_budget`, `end`), `steps`, `total_mib[]`, `gbps_first[]`, `gbps_last[]`, `dxgi_budget_mib[]`, `dxgi_usage_mib[]`, `meets_20p9` (`threshold_mib - 1024 >= 21402`, which is 20.9 GiB).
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
- `ntload`: `k_amd_nt_stream` is `k_amd_stream_sum` with each load written as `__builtin_nontemporal_load`. One round is: stream a 2.4 GiB weight buffer, then read a 60 MiB state buffer, timed. Case A streams the weights with normal loads, case B with nontemporal loads. 10 rounds each, median.
  - `metrics`: `gbps_state_normal`, `gbps_state_nt`, `gbps_weights_normal`, `gbps_weights_nt`, `state_ratio`, `meets_1p3x` (`state_ratio >= 1.3`).
  - Pass: all sums equal the host's. The cache-policy operand is in `probes.json` (Task 36); the check does not read it.
- `phase`: 256 spans of 1.183 MB (one IQ3_XXS expert), each read by its own workgroup in one launch. Three layouts in one 512 MiB buffer: every span starts at the same phase inside 4 KiB; spans start at 16 phases 256 B apart; spans start at random 256 B phases. 10 launches each, median.
  - `metrics`: `gbps_same`, `gbps_spread16`, `gbps_random`, `spread_pct` (best over worst, minus 1, in percent), `meets_5pct` (`spread_pct >= 5`).
  - Pass: all sums equal the host's.

- [ ] **Step 1: Write the failing test**: neither line says `not built`.
- [ ] **Step 2: Commit and push** `git commit -m "Add failing stream probe tests"`. Verify (CI): `hip-selftest` red.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Commit and push** `git commit -m "Add nontemporal load and address phase checks"`. Verify (CI): all jobs green; zero scratch. After Task 36 is in, `probes.json` has a non-null `nt_policy`.

### Task 42: Selftest checks `iu4ord` and `hwid` (CI, then home)

Spec: collectors C11 (the order part) and C8.

**Files:**
- Modify: `csrc/amd/checks_probe.hpp` (replaces the stub)

**Interfaces:**
- `iu4ord`: `k_amd_iu4_probe` runs 64 IU4 WMMA tiles in registers. In tile p the A operand holds the value 1 in nibble p of lane 0's two words and 0 elsewhere; B holds the value `j + 1` in nibble j, clipped to 15. The output cell that is not zero, and its value, give the K index that nibble p maps to.
  - `metrics`: `order` (the K index per nibble), `is_permutation`, `matches_r5n` (true when the order is the one `r5n`'s host model assumes).
  - Pass: `is_permutation`. If `matches_r5n` is false, `r5n`'s `reg_ok` has failed for the same reason, and the order printed here is the fix.
- `hwid`: the header tests `__has_builtin(__builtin_amdgcn_s_getreg)`. Without it: `has_builtin: false`, `pass: true`, no kernel. With it: `k_amd_hwid` stores each workgroup's `HW_REG_HW_ID1` value over 1,000 launches of `x.cus * 4` workgroups.
  - `metrics`: `has_builtin`, `distinct_values`, `field_or` and `field_and` (the bitwise OR and AND of all values, so the layout can be read off), `arrays_seen` and `wgps_seen` (under the layout in LLVM's register description; `null` when the values do not fit it), `stable` (the set of values is the same in the first and the last 100 launches), `meets_12` (`arrays_seen == 12`), `has_setprio` (`__has_builtin(__builtin_amdgcn_s_setprio)`, for technique 8).
  - Pass: the kernel returned a value for every workgroup.

- [ ] **Step 1: Write the failing test**: neither line says `not built`.
- [ ] **Step 2: Commit and push** `git commit -m "Add failing probe tests"`. Verify (CI): `hip-selftest` red.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Commit and push** `git commit -m "Add IU4 nibble order and hardware id probes"`. Verify (CI): all jobs green. Whether the two builtins exist is known from this build, before any home run.

### Task 43: Engine dump flags for the offline analyses (CI)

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

### Task 45: Home runs `day-one` and `offline` (local, then home)

**Files:**
- Modify: `tools/amd/run.py`, `docs/amd/HOME_RUNS.md`
- Test: `tests/test_amd_run_subcommands.py`

**Interfaces:**
- Consumes: `_caps`, `_target`, `_checks`, `Run`, `_launch`, `_engine`, `_engine_files`, `_accuracy`, as Task 33 uses them; `offline` (Task 44); the checks of Tasks 30a to 42; the flags of Task 43; `probes.json` beside `selftest_exe`.
- `experiments` (built) changes in one place: its `r1m` step adds `--table <ple_gguf>`.
- `_caps` (built) changes in one place: it skips the `caps_engine` step when it is given no engine token, so `day-one` needs no engine and no model.
- New subcommands, registered in `SUBCOMMANDS`. `--quick` applies to both.

| Subcommand | Steps | `results` and pass rule |
|---|---|---|
| `day-one` | `caps` (selftest names `dot2 cgemm coissue handoff ntload phase iu4ord hwid paging`; no engine token). `selftest`: `--check r0,r5,cgemm,coissue,dot2,handoff,ntload,phase,iu4ord,hwid`. `probes`: read `probes.json`. Last, unless `--no-paging`: `paging`: `--check paging --allow-overcommit` | `checks`; `probes`; `verdicts` and `errors` (table below); `exact_prefill_goal`. Needs `selftest_exe` only: no model is loaded. Failed when `caps` fails, R0 does not pass, a check line is missing, a check reports `pass: false`, or a step exits non-zero. Never failed by a `drop` |
| `offline` | `caps` (engine tokens `trace-tree tree-experts dump-idx`). `code`: HumanEval as `tree-log` runs it, with `--trace-tree <d> --trace <d> --trace-u --trace-tree-experts` (`--he-limit 20` with `--quick`). `chat`: the 4 prose prompts, same flags. `idx`: one prompt of 270,000 tokens built as `gate-a` builds its long prompt, `ENGINE --max-seq 300000 --mode nospec --max-new 8 --dump-idx <d>` (skipped with `--quick`). Then `anchor`, `shortlist` and `union` on each of code and chat; `pq`; `entropy` on `trunk_gguf` | One result per analysis with its source file; `verdicts`; `errors`. Failed when `caps` fails, a run exits non-zero, a log is missing, or an analyser raises. A `drop` or `no_data` is not a failure. After a failed `idx` the other analyses still run |

- **`day-one` verdicts.** Each is `keep`, `drop` or `no_data`, by `_target` on the named metric. `no_data` when the line is missing, `pass` is false, or the metric is absent.

| Verdict | Check | `keep` when | Keep or kill number | Decides |
|---|---|---|---|---|
| `wmma_peak` | `r5` | `meets_105tflops` | register-only FP16 WMMA at least 105 TFLOPS | Exact prefill |
| `gemm_go` | `cgemm` | `meets_75tflops` | at least 75 TFLOPS with the decode | Exact prefill; rule K2 |
| `gemm_credible` | `cgemm` | `meets_34tmacs` | at least 34 T MAC/s | Exact prefill |
| `coissue` | `coissue` | `meets_71` | at least 71 T MAC/s combined | GLM T1 |
| `dot2` | `dot2` | `meets_10p5`, and `probes.dual_dot2acc > 0` | 10.5 T MAC/s useful at 4 columns, pairs present | Technique 16; peak |
| `handoff` | `handoff` | `fresh_clean` and `meets_1p5x` | zero stale reads on fresh lines; plain loads 1.5x atomic | Rule K7 |
| `ntload` | `ntload` | `meets_1p3x` | state read 1.3x faster | Technique 10 |
| `phase` | `phase` | `meets_5pct` | 5% between best and worst phase | Technique 20 |
| `affinity` | `hwid` | `has_builtin` and `meets_12` | all 12 shader arrays seen | Technique 6's affinity part |
| `paging` | `paging` | `meets_20p9` | threshold minus 1,024 MiB at least 20.9 GiB | 1M in VRAM; technique 15 |

  - `dot2` is `drop` when `has_builtin` is false or `probes.dual_dot2acc` is 0; `no_data` when `probes.json` is missing or the count is `null`.
  - `affinity` is `drop` when `has_builtin` is false.
  - `iu4ord` has no verdict; `results["iu4_order"]` carries `order` and `matches_r5n`.
  - `exact_prefill_goal`: `stretch` when `wmma_peak` and `gemm_go` are both `keep`; `restate` when `wmma_peak`, `gemm_go` or `gemm_credible` is `drop`; `no_data` otherwise. It is a label for the owner, not a decision.
- **`offline` verdicts** are the analysers' own (Task 44's table).
- `docs/amd/HOME_RUNS.md`. Under "Get the Windows build": steps 10 and 11 need an artifact built after this revision, and `probes.json` must stay beside the executables. Step 8 gains one line: the mailbox soak now reads the PLE file; use the desktop normally, with a browser and a video open, and the display on the XTX. Under "Steps, in order":
  - `10. python -m tools.amd.run day-one --config home.json`. No model needed. About ten minutes. It ends with a memory sweep that fills the card on purpose, so the desktop may slow down for a few seconds. Run it once on an idle desktop and once with a browser and a 4K video playing, and send both directories. `--no-paging` skips the sweep.
  - `11. python -m tools.amd.run offline --config home.json`. Logs HumanEval and the chat prompts with extra fields, runs one 270K-token prompt, then scores everything offline. No number from this run is a speed.

- [ ] **Step 1: Write the failing tests** (doubles as in the file; the selftest double takes the metrics to print per check; a `probes.json` fixture sits beside it)

```python
class DayOne(EngineBase):
    def test_day_one_all_keep(self):                       # ten verdicts "keep", exact_prefill_goal "stretch"
    def test_day_one_old_selftest_fails_at_caps(self):     # --list lacks cgemm -> failed_step "caps"
    def test_day_one_stub_is_no_data(self):                # cgemm pass false, note "not built" -> failed, verdict "no_data"
    def test_day_one_missed_targets_are_drops(self):       # every meets_* false, every pass true -> status ok
    def test_day_one_dot2_needs_pairs(self):               # meets_10p5 true, dual_dot2acc 0 -> "drop"
    def test_day_one_dot2_without_probes_is_no_data(self):
    def test_day_one_missing_builtin_is_a_drop(self):      # has_builtin false, pass true -> "drop", status ok
    def test_day_one_goal_restate(self):                   # meets_105tflops false -> "restate"
    def test_day_one_paging_runs_last_with_flag(self):     # argv has "--allow-overcommit"; it is the last step
    def test_day_one_no_paging_skips_it(self):
    def test_day_one_loads_no_model(self):                 # no engine step in steps
class Offline(EngineBase):
    def test_offline_reports_all_analyses(self):
    def test_offline_old_engine_fails_at_caps(self):       # AMD_CAPS lacks dump-idx
    def test_offline_quick_skips_idx(self):                # pq verdict "no_data", status ok
    def test_offline_idx_failure_keeps_other_results(self):
    def test_offline_drop_is_not_a_failure(self):
class Experiments(EngineBase):
    def test_experiments_r1m_gets_the_ple_table(self):     # argv has ["--table", cfg["ple_gguf"]]
```

- [ ] **Step 2: Run** `python -m unittest tests.test_amd_run_subcommands -v` (local). Expected: FAIL, unknown subcommands.
- [ ] **Step 3: Implement** the two subcommands, the `--table` argument and the `HOME_RUNS.md` lines.
- [ ] **Step 4: Run** `python -m unittest discover -s tests -v` (local). Expected: all OK.
- [ ] **Step 5: Commit and push** `git commit -m "Add day-one and offline home runs"`. Verify (CI): `python` green.
- [ ] **Step 6 (home, with the artifact of the last green run):** `day-one` twice, `experiments`, `tree-log`, `offline`. Expected: each directory has `summary.json` with a verdict per row above.

---

## Order and parallel work

Built and green on `amd/p1b`: **24, 25, 26, 27, 28, 29, 30, 33**. Everything below starts from that branch.

| Group | Tasks | Files | Runs |
|---|---|---|---|
| A, first | **34** | `selftest_amd.cpp`, the stub headers, the CLI test | Alone. It unblocks groups B and D |
| B, selftest body | **30a** | `selftest_amd.cpp` (two metric lines), `run.py` (`_TARGETS`) | After 34. Beside everything except 45 |
| C, host | **35** | `arith_host.hpp`, one new test | From the start, beside 34 |
| D, one header each | **31**, **32**, **38**, **39**, **40**, **41**, **42** | one `checks_*.hpp` each | After 34, all side by side. None of them edits `selftest_amd.cpp`: 34 parsed their options |
| D, after C | **36**, **37** | `checks_dot2.hpp`, `checks_cgemm.hpp`; 36 also owns `probe_report.py` and the workflow steps | After 34 and 35, side by side |
| E, engine | **43** | `engine_iq.cu`, `snap_trace.hpp` | From the start. It follows 29 in the engine chain |
| F, analysers | **44** | `offline.py` | From the start. It tests against records built in the test |
| G, last | **45** | `run.py`, `HOME_RUNS.md` | After 30a and 44 (it shares `run.py` with 30a and imports 44). It meets the checks and flags only through doubles, so it does not wait for groups D and E |

- Up to four things run at once from the start: 34, 35, 43, 44. After 34 and 35, nine checks run side by side.
- 31 and 32 inherit commit `32c69e1` (the `stall_ticks` wait) and fix `21e2ef1` (the release store) through Task 26, which is on `amd/p1b`.
- The CLI test file is written once, by 34. Later tasks each add one line to it; the lines are independent.
- The `--caps` line is extended once more, by 43.
- The integration branch for the home artifact is `amd/p1b` plus all of the above, one CI run green on it, before anyone runs step 10.

## Left for the Phase 2 plan

| Item | Why it is not here |
|---|---|
| N6, 4-bit expert activations in prefill | Not a small collector. The reference prefill feeds experts from int8 blocks on some paths and BF16 through BLAS on others, and the router reads the same buffer; a faithful rounding touches the gate/up and down launches in at least four dispatch branches, each needing its own `#ifdef` pair. Its kill number (148) is also for the IQ3_XXS track, and the owner's Gate B baseline is not in yet. |
| N7 and every lm_head bound (GLM T2, Qwen #7) | Needs the Q6_K head decoded and a dump of the head input. Three estimates put the bound far too loose. Parked in revision 3. |
| N3, block-2 accepted length | The log gives `p8`. The second number needs a second drafter pass at shifted positions, which changes the draft path rather than logging it. |
| A top-20 drafter head | A new kernel. `miss_depth_hist` says whether it is worth building. |
| The top-512 rule (C30) | The reference selects by bins; `topk512_exact` and R11c use a plain top-512 (spec section 1.4). Phase 2 chooses the rule and adds the host function. R11c's rate result stands either way. |
| N5 per token | Belongs to the fast prefill tape. Task 29 tests the exactness claim per chunk. |
| A trained LiteTree head, and prediction carry | Only if the oracle verdict is `keep`. |
| C1 stage cost, C4 frame pacing, C9 priority ping-pong, C13 two-turn elision, C14 GDN tree exactness, C15 1M addressing, C16, C18 | Still wanted (spec section 7). Not in the owner's list for this revision. C9 waits for `has_setprio` from Task 42. |
| A VRAM PLE row cache (DeepSeek #10), WGP-paired tiles (ChatGPT #2) | Parked in revision 3: the first only if R1m fails, the second only if `hwid` finds the builtin. |
| Lazy commit, commit beside the drafter, the compressed-operand kernel itself | Design rules K1 to K9 are built in Phase 2. This plan only measures what they rest on. |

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
| Register-only FP16 WMMA; compressed-operand IQ3_XXS GEMM; VALU beside WMMA; dot2acc at 1 to 8 columns and its pair count | `day-one` | Whether exact prefill at 12,069 stays a goal; technique 16; peak |
| Stale reads on fresh lines; plain against atomic read rate | `day-one` | Rule K7 |
| FP16 exactness of integer operands; share of scaled FP16 weights that round; card error against float64 | CI (Task 35), `day-one` | Rule K1 |
| WDDM paging threshold, idle and loaded | `day-one` | 1M and 512K in VRAM; technique 15 |
| Nontemporal state reads; expert address phases; IU4 nibble order; `HW_REG_HW_ID1` layout; whether `s_getreg` and `s_setprio` are builtins | `day-one`, CI | Techniques 10, 20, 13, 6 and 8 |
| Anchor hit rate; shortlist coverage; union-priced tree gain and measured U; PQ candidate fraction; IQ3_XXS entropy and the share of magnitude 62 | `offline` | Techniques 17, 19, 5, 18; Qwen #4; U for every round figure |

## Known limits

- CI has no AMD GPU. Tasks 27 to 43 prove compilation, argument handling and zero scratch; the device results are first known at home.
- The simulated trees in the analysers ignore suffix grafts, so the runs use `dflash2` mode, where there are none. In `hybrid` mode the gain applies to the drafted rounds only.
- R11c's drifting queries are synthetic; its rate is not a prediction for real keys. It tests the plain top-512 rule, not the reference's bin rule.
- R1m measures wait with the device's `wall_clock64()`, read at each poll, so a wait is resolved to one poll gap. Without `--table` it uses 1 GiB of anonymous memory, which pages less than the real table; `table_kind` says which ran.
- R12 cannot choose which WGP runs a workgroup. Its second-touch result is "another workgroup", not "another WGP", unless `hwid` shows the placement.
- The parent rule, the `AMD_CAPS` line and the flag refusals are tested in CI. The records the engine writes (`tree.jsonl`, `rr_hit`, the prefill head rows, `ex`, the indexer dumps) are first produced at home; the home runs fail or report `no_data` when one is absent or does not replay, and never a `keep`.
- `caps` proves a binary knows a flag or a check, not that it is the newest build. `env.json` still records each binary's hash.
- The chat round count is an estimate from R9's thresholds. If the answers stop early the chat verdict is `no_data`; the run's verdict is the code one.
- `probes.json` may come from the Linux build when the Windows SDK has no disassembler. The two compilers can pair instructions differently, so a Linux pair count is a hint for the Windows binary; `source` says which it is. The home rate decides in the end.
- `dot2` and `cgemm` run on a slab filled by pattern, not on real weights. Real index and sign statistics do not change the instruction count, so the rate carries over; `offline`'s entropy result is the check on that.
- `cgemm` is one kernel written for a measurement. A rate under the bar says this kernel is too slow, not that none can be faster. A `restate` label therefore goes to the owner with the kernel's VGPR count and its pair count, not as a final answer.
- `coissue` mixes waves, not instructions inside one wave. That is the form GLM proposed.
- `handoff` can only show staleness that happens within 10^7 handoffs. Zero stale reads on fresh lines is evidence, not proof; rule K7 also keeps a debug mode with atomics.
- `paging` goes past the VRAM reserve by design and may slow the desktop for a few seconds. It never changes a driver or registry setting. Off Windows it has no DXGI numbers.
- `pq_fraction` uses random codebooks and a sample of groups, so it overstates the surviving fraction.
- `shortlist_coverage` needs the top 64 per verify node in the step trace. If the trace carries them only for the first node, the result is `no_data` and a small flag is added in Phase 2.
- `union_sim` prices nodes with predicted experts and a linear time model (0.055 ms per distinct expert per layer). It ranks ideas; it does not predict tok/s.
- Mythos's reading of LLVM (the dot2acc VOPD component, `fdot2` under dot10-insts) was not checked again here. Task 36's build answers it.

## Review dispositions

Gemini's review of 2026-12-15 (3 critical, 6 important, 5 minor) was checked against the code. All 14 findings are real and are fixed in the tasks above; none is rejected whole. Two claims inside them are narrower than stated:

- Tree parents (critical 1): "linear rounds never copy `d_tree_spec` into `h_tree_pin`" holds only with the tree off (`csrc/engine_iq.cu:4084-4099`, `:4163-4165`). A tree-active round that comes out linear does copy it (`:3629`, `:3640`, `:4107`, `:4140`). The fix reads `h_tree_pin` on `tree` rounds only, so it does not depend on which.
- R12 first read (minor 13): that a buffer of 96 MiB or less is "already warm in the Infinity Cache" after its fill is not established; whether compute loads are served from that cache is what part 1 measures (`docs/superpowers/specs/2026-12-15-amd-novel-techniques.md:68`, `:83`). The eviction pass is added all the same, since the L2 part of the claim is enough.

Revision 2 of this plan (2026-12-15) was written while the Gemini re-check of the first revision was still queued. Its findings on Tasks 24 to 30 and 33, if any, are fixed on the built code and noted here when they arrive. Tasks 30a to 45 have not been reviewed yet.
