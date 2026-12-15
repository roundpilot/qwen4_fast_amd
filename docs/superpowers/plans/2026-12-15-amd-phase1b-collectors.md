# qwen4_fast on RX 7900 XTX: Phase 1b Data Collectors Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the collectors and analysers that let one more home session on the RX 7900 XTX decide which new techniques (LiteTree re-ranking, N1, N2, N4, N5, N8) go into the Phase 2 plan.

**Architecture:** Addendum to the Phase 0-1 plan; tasks continue at 24. Three kinds of collector: engine log flags inside `#ifdef Q4_AMD_HIP`, model-free checks added to `selftest_amd`, and stdlib Python analysers. Two new `tools/amd/run.py` subcommands (`tree-log`, `experiments`) run them, one command and one directory each. No fast-path kernel is built here.

**Tech Stack:** C++17, HIP (ROCm 7.x, gfx1100), Python 3.13 stdlib, GitHub Actions (`amd.yml`).

**Spec:** `docs/superpowers/specs/2026-12-15-amd-novel-techniques.md` (section 8 lists the checks; sections N1 to N8 give each experiment). Parent: `docs/superpowers/specs/2026-12-14-amd-7900xtx-port-design.md` (Goal 0 is the RTX 4090 floor). LiteTree: `docs/superpowers/research/2026-12-15-solospec-notes.md`. Formats and tools: `docs/superpowers/plans/2026-12-14-amd-7900xtx-phase0-1.md`, section "Shared formats". Repo rules: `AGENTS.md` section 7.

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
- Kill rules, copied: LiteTree "drop the idea if the oracle gain is under 5% accepted length on code prompts"; N1 expert part "Kill ... below 80%" recall; R12 "at least 25% less wall time, identical checksums"; N2 "zero stale or torn reads (checksums), p99 wait under 100 us, zero aborts"; N4 "bit-equal to a scalar result and at least 1.6x faster"; N8 "selections identical to the scalar rule; second-pass rate under 5%"; N5 "Snapshot hashes ... must be equal; first-token logits equal"; grid "every `iq3xxs_grid` byte is in {4, 12, ..., 52, 62}".
- A missed speed or rate target is a result, not a failed run. A check fails only on a wrong value, an abort, a reset or a missing measurement. So every check's `pass` is correctness only; each target is a boolean metric beside it (`meets_1p6x`, `within_rate`, `meets_25pct`, `meets_100us`), and `run.py` turns that metric into a `keep` or `drop` verdict with status `ok`. A measurement that is missing gives the verdict `no_data`, never `keep` or `drop`.
- The engine ignores flags it does not know (the argument loop at `csrc/engine_iq.cu:4566-4682` has no final `else`). Every home run therefore starts with the `caps` step of Task 33, and no task relies on an old binary failing by itself.
- No number from CI is a performance result. Only saved home logs are quoted.
- Python is stdlib only. Code comments are one line. Commit messages are plain, with no attribution lines.
- Network: scripts contact `127.0.0.1` only. Never contact 172.27.48.154. No ping or scan.

## Review Focus

Most likely first. Each has a pinning test in the named task.

1. The Windows artifact at home predates this addendum (no `--trace-tree`, no `r12`). An old engine ignores the new flags and an old selftest exits 2 on a new check name, so both subcommands first run the `caps` step: `failed_step` is `caps`, the error names the binary and what it lacks, and nothing long has started. It never reports a verdict. Tasks 27 to 29 (the line), Task 33 (the check).
2. `tree.jsonl` comes from a run that died or does not replay (truncated last line, `accepted` that the logged tree cannot produce): the analyser stops with the prompt and line named. Task 24.
3. Too few rounds to judge (a `--quick` run, short outputs): the verdict is `no_data`, never `keep` or `drop`. Task 24.
4. One experiment's step crashes inside `experiments`: the other experiments still run, `summary.json` lists the error per experiment and names the first failed step. Task 33.
5. No device, or a check cannot get its memory: the new selftest checks print one refused or failed JSON line each and never allocate past free minus 1,024 MiB. Tasks 30 to 32.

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
| `csrc/amd/selftest_amd.cpp` | checks `r5n`, `r11c`, `r12`, `r1m` |
| `csrc/engine_iq.cu` | `--caps`, `--trace-tree`, `--trace-router`, `--pf-elide-last`, head rows on the last prefill record (AMD build only) |
| `tests/amd/test_iq3xxs_grid.cpp` | new host test |
| `.github/workflows/amd.yml` | one cross-check line in `host-cpp` |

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

### Task 31: Selftest check R12, second-touch reads and the load-ahead tape (CI, then home)

**Files:**
- Modify: `csrc/amd/selftest_amd.cpp`
- Test: `tests/amd/test_selftest_cli.sh`

**Interfaces:**
- Consumes: `load_claim`, `r12_wide`, `r12_narrow`, the R12 constants, `tape_claim`, `tape_wait` (with R1b's `stall_ticks`, not a poll count), `tape_publish`, `stream_sum`.
- Produces check `r12`:
  - Memory: before any allocation the check reads free VRAM with `hipMemGetInfo`, as R5 does (`csrc/amd/selftest_amd.cpp:997-1000`). It needs 128 MiB + 512 MiB for part 1 and 1.2 GiB plus the tape arrays for part 2; part 1's buffers are freed before part 2 allocates. When either part does not fit in free minus 1,024 MiB the check fails with `not enough free VRAM` in `note` and allocates nothing.
  - Part 1: buffers of 4, 16, 64 and 128 MiB, and one 512 MiB eviction buffer (over five times the 96 MB Infinity Cache, so a pass over it leaves none of the test buffer in L2 or that cache). Per size: fill the buffer; run `stream_sum` over the whole eviction buffer, untimed; read the buffer once, timed (`gbps_first_<mib>`, a cold read); then read it five more times back to back with nothing in between (`gbps_second_<mib>`, median of the five). Without the eviction pass the fill itself would leave the buffers that fit a cache warm, and the first read would not be a cold number. `metrics`: `gbps_first_<mib>`, `gbps_second_<mib>`, `evict_mib`. Record only.
  - Part 2: `k_amd_tape_load(..., int mode)`, one launch per tape, on a 1.2 GiB weight buffer (every wide stage reads its own bytes). Mode 0: a waiting workgroup polls. Mode 1: it first copies its claimed task's 60 KiB into LDS and computes from there. Mode 2: mode 1, and while its dependency is not ready it takes LOAD tasks through `load_claim` and reads their bytes. The LDS array is declared in every mode so occupancy is equal. Outputs go to a 128 x 320 word array with no slot reuse. `narrow_iters` is calibrated so a narrow stage takes about 20 us. 20 launches per mode, median.
  - `metrics`: `narrow_us`, `ms_off`, `ms_lds`, `ms_touch`, `saving_pct_lds`, `saving_pct_touch`, `meets_25pct`, `outputs_equal`, `aborts`.
  - Pass: outputs equal across the three modes, wide stages 1 and 3 equal the host's `r12_wide` values, zero aborts. The 25% target is reported, not enforced.

- [ ] **Step 1: Write the failing test**: `--list` gains `r12` at the end; with no device `--check r0,r12` prints a refused line.
- [ ] **Step 2: Commit and push** `git commit -m "Add failing R12 CLI test"`. Verify (CI): `hip-selftest` red.
- [ ] **Step 3: Implement** the check.
- [ ] **Step 4: Commit and push** `git commit -m "Add second-touch and load-ahead tape check R12"`. Verify (CI): all jobs green; `k_amd_tape_load` has zero scratch and its VGPR count is in the report.

### Task 32: Selftest check R1m, the tape with a host mailbox (CI, then home)

**Files:**
- Modify: `csrc/amd/selftest_amd.cpp`
- Test: `tests/amd/test_selftest_cli.sh`

**Interfaces:**
- Consumes: the mailbox functions and `DeviceSysAtomics`; R1b's tape, expected checksums and host loop; `hipHostMalloc` with the mapped flag, as R3a uses it.
- Produces check `r1m --minutes N [--workgroups a,b,c]`:
  - `k_amd_tape_mbox`: R1b's tape, with two additions. Task 0 of stage 0 calls `mbox_post`. Task 0 of stage 15 (the first stage after one layer's worth) calls `mbox_wait` with the launch's sequence number, then `mbox_bad`, before it publishes. The reply is checked, not mixed into the stage data, so `r1b_expected_checksum` still applies. `k_amd_tape_step` is not edited, so its disassembly check in CI stays as it is.
  - A host thread spins on `mbox_serve` for the length of the check. The `Mailbox` lives in mapped host memory; if that allocation fails the check fails with the reason in `note`.
  - `metrics`: R1b's (with its `wall_clock_khz`), plus `mbox_bad`, `wait_us` (median, p99, max; each launch's `wait_ticks` from `mbox_wait`, written to the launch's output and converted with `wall_clock_khz`), `wait_us_p99`, `serve_us` (median, p99), `meets_100us` (`wait_us_p99 <= 100`). The check fails with a note when the clock rate is missing, as R1b does.
  - Pass: R1b's rule (which already fails on any abort, and an `mbox_wait` that sees no host progress for 20 ms sets `abort`) and `mbox_bad == 0`. These are the kill rule's "zero stale or torn reads" and "zero aborts". The 100 us target is reported in `meets_100us`, not enforced: a slow mailbox is a `drop` verdict for N2 in Task 33, not a failed check, as with `meets_1p6x`, `within_rate` and `meets_25pct`.
  - `mbox_wait` gets R1b's `stall_ticks` (20 ms of device time without `rep_seq` moving). That bound is 200 times the 100 us target and is not derived from it, so a wait longer than 100 us is measured, not aborted.
  - The mechanism that keeps the device from reading a stale `rep_seq` is stated in one comment line and in the commit message, as Task 22 did for stage data.

- [ ] **Step 1: Write the failing test**: `--list` prints `r0 r1 r1b r1m r2 r3a r3b r4 r5 r5n r11 r11c r12`; `--check r1m --minutes 0` exits 2 with the existing `--minutes` message; with no device `--check r0,r1m` prints a refused line. In review, confirm the pass expression has no term in `wait_us_p99`.
- [ ] **Step 2: Commit and push** `git commit -m "Add failing R1m CLI test"`. Verify (CI): `hip-selftest` red.
- [ ] **Step 3: Implement** the kernel and the check.
- [ ] **Step 4: Commit and push** `git commit -m "Add persistent-kernel mailbox check R1m"`. Verify (CI): all jobs green; `k_amd_tape_mbox` has zero scratch.

### Task 33: Home runs `tree-log` and `experiments` (local, then home)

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

---

## Order and parallel work

- Independent, separate files, no shared interface: **24, 25, 26**.
- Engine tasks share `csrc/engine_iq.cu` and run in order: **27** (after 24), **28**, **29**.
- Selftest tasks share `csrc/amd/selftest_amd.cpp` and run in order: **30** (after 25), **31** (after 26), **32** (after 26).
- The engine chain and the selftest chain are independent of each other and can run side by side.
- **33** needs 24 and 28 (it imports them); it tests against doubles, so it can run beside 29 to 32. It meets the `AMD_CAPS` line, the prefill head rows and the selftest's `--list` only through those doubles.
- **26** starts from commit `32c69e1` (the `stall_ticks` wait); 31 and 32 inherit that through 26.
- The `--caps` line is created by 27 and extended by 28 and 29. They already run in that order, so the review changed no ordering.

## Left for the Phase 2 plan

| Item | Why it is not here |
|---|---|
| N6, 4-bit expert activations in prefill | Not a small collector. The reference prefill feeds experts from int8 blocks on some paths and BF16 through BLAS on others, and the router reads the same buffer; a faithful rounding touches the gate/up and down launches in at least four dispatch branches, each needing its own `#ifdef` pair. Its kill number (148) is also for the IQ3_XXS track, and the owner's Gate B baseline is not in yet. |
| N7, head survivor share | Needs the Q6_K head decoded into bit planes and 0.5 G products per token. Stdlib Python cannot do that in useful time, so it means a host C++ tool, a new engine dump of the head input and a new artifact. It ranks last in the techniques document. |
| N3, block-2 accepted length | The log gives `p8`. The second number needs a second drafter pass at shifted positions, which changes the draft path rather than logging it. |
| A top-20 drafter head | A new kernel. `miss_depth_hist` says whether it is worth building. |
| N8 on real key dumps | Needs a key dump flag and a loaded model; it belongs with the wide indexer (L1). R11c covers the mechanism. |
| N5 per token | Belongs to the fast prefill tape. Task 29 tests the exactness claim per chunk. |
| A trained LiteTree head, and prediction carry | Only if the oracle verdict is `keep`. |

## Measurements the Phase 2 plan gets from this addendum

| Measurement | From | Decides |
|---|---|---|
| Baseline, logits-only, bigram and oracle accepted length; `p8`; candidates missed per depth | `tree-log` | LiteTree re-ranking; N3's first input; a wider head |
| Second-read GB/s at 4 to 128 MiB; tape time with and without loads | `experiments` (R12) | N1, and whether D7 is reopened |
| Next-layer router recall per layer | `experiments` | N1's expert part |
| Mailbox wait and torn or stale reads over 30 minutes | `experiments` (R1m) | N2, and whether R3b is still needed |
| IU4 rate; nibble columns against 8 IU8 columns | `experiments` (R5n) | N4 |
| Second-pass rate and time with threshold carry | `experiments` (R11c) | N8 |
| Equality with layer 39 elided in prefill | `experiments` | N5 |

## Known limits

- CI has no AMD GPU. Tasks 27 to 32 prove compilation, argument handling and zero scratch; the device results are first known at home.
- The simulated trees in the analyser ignore suffix grafts, so the runs use `dflash2` mode, where there are none. In `hybrid` mode the gain applies to the drafted rounds only.
- R11c's drifting queries are synthetic; its rate is not a prediction for real keys.
- R1m measures wait with the device's `wall_clock64()`, read at each poll, so a wait is resolved to one poll gap.
- The parent rule, the `AMD_CAPS` line and the flag refusals are tested in CI. The records the engine writes (`tree.jsonl`, `rr_hit`, the prefill head rows) are first produced at home; `tree-log` and `experiments` fail or report `no_data` when one is absent or does not replay, and never a `keep`.
- `caps` proves a binary knows a flag or a check, not that it is the newest build. `env.json` still records each binary's hash.
- The chat round count is an estimate from R9's thresholds. If the answers stop early the chat verdict is `no_data`; the run's verdict is the code one.

## Review dispositions

Gemini's review of 2026-12-15 (3 critical, 6 important, 5 minor) was checked against the code. All 14 findings are real and are fixed in the tasks above; none is rejected whole. Two claims inside them are narrower than stated:

- Tree parents (critical 1): "linear rounds never copy `d_tree_spec` into `h_tree_pin`" holds only with the tree off (`csrc/engine_iq.cu:4084-4099`, `:4163-4165`). A tree-active round that comes out linear does copy it (`:3629`, `:3640`, `:4107`, `:4140`). The fix reads `h_tree_pin` on `tree` rounds only, so it does not depend on which.
- R12 first read (minor 13): that a buffer of 96 MiB or less is "already warm in the Infinity Cache" after its fill is not established; whether compute loads are served from that cache is what part 1 measures (`docs/superpowers/specs/2026-12-15-amd-novel-techniques.md:68`, `:83`). The eviction pass is added all the same, since the L2 part of the claim is enough.
