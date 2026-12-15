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
- Device code flags stay `-x hip -O3 -fno-fast-math -ffp-contract=off`.
- Collectors change no output: a run with a new log flag produces the same token ids as a run without it.
- Home runs are greedy (temperature 0), one command, one directory under `benchmarks/a2a_rx7900xtx_heretic_v3/`, and every number in `results` names its source log.
- Kill rules, copied: LiteTree "drop the idea if the oracle gain is under 5% accepted length on code prompts"; N1 expert part "Kill ... below 80%" recall; R12 "at least 25% less wall time, identical checksums"; N2 "zero stale or torn reads (checksums), p99 wait under 100 us, zero aborts"; N4 "bit-equal to a scalar result and at least 1.6x faster"; N8 "selections identical to the scalar rule; second-pass rate under 5%"; N5 "Snapshot hashes ... must be equal; first-token logits equal"; grid "every `iq3xxs_grid` byte is in {4, 12, ..., 52, 62}".
- A missed speed or rate target is a result, not a failed run. A check fails only on a wrong value, an abort, a reset or a missing measurement.
- No number from CI is a performance result. Only saved home logs are quoted.
- Python is stdlib only. Code comments are one line. Commit messages are plain, with no attribution lines.
- Network: scripts contact `127.0.0.1` only. Never contact 172.27.48.154. No ping or scan.

## Review Focus

Most likely first. Each has a pinning test in the named task.

1. The Windows artifact at home predates this addendum (no `--trace-tree`, no `r12`): the run fails at the first step with the step named and a message that the build is too old; it never reports a verdict. Task 33.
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
| `csrc/amd/snap_trace.hpp` | `TraceWriter::open` file name, `num` |
| `csrc/amd/selftest_amd.cpp` | checks `r5n`, `r11c`, `r12`, `r1m` |
| `csrc/engine_iq.cu` | `--trace-tree`, `--trace-router`, `--pf-elide-last` (AMD build only) |
| `tests/amd/test_iq3xxs_grid.cpp` | new host test |
| `.github/workflows/amd.yml` | one cross-check line in `host-cpp` |

## Shared formats (additions)

**Tree log**: `<dir>/tree.jsonl`, written by the engine under `--trace-tree <dir>` through `TraceWriter`. One line per speculative round:

```json
{"step": 12, "kind": "tree", "pos": 345, "n": 8, "prompt": 0,
 "tok": [8 ints], "parent": [8 ints], "verify": [8 ints],
 "cand_ids": [112 ints], "cand_logits": [112 floats],
 "out_ids": [3 ints], "hash": {}, "accepted": 3, "ms": 0}
```

- `kind`: `tree` (branched), `linear` (drafted chain), `lookup` (prompt-lookup burst; no `cand_*`).
- `n` is the verify length T. `tok[i]` is node i's token (node 0 is the anchor), `parent[i]` its parent (-1 for node 0), `verify[i]` the target's argmax after node i's path.
- `cand_ids` and `cand_logits` are the drafter's 7 x 16 candidates, row-major by block position.
- `out_ids` are the `accepted` ids the round committed. `prompt` counts `generate_spec` calls from 0; warmup is not logged.

**Router fields**: with `--trace-router`, each `verify` record of the step trace adds `"rr_hit": [39 ints]` and `"rr_act": [39 ints]`, for layers 1 to 39: the size of (predicted union ∩ actual union) and of the actual union of routed experts over the round's tokens. The prediction for layer L is layer L's router applied to layer L-1's MoE input.

**New selftest checks**: `r5n`, `r11c`, `r12`, `r1m`, same JSON line as before. `--list` prints `r0 r1 r1b r1m r2 r3a r3b r4 r5 r5n r11 r11c r12`. The existing checks and the `risk` subcommand do not change.

---

### Task 24: Tree oracle analyser (local)

**Files:**
- Create: `tools/amd/tree_oracle.py`
- Test: `tests/test_amd_tree_oracle.py`

**Interfaces:**
- Consumes: the tree log format above.
- Produces:
  - `read_tree(dir) -> list[dict]`: `ValueError("tree.jsonl line N: <reason>")` on malformed JSON, a missing key, or lengths that disagree (`tok`, `parent`, `verify` of length `n`; `cand_*` of length 112 unless `lookup`; `out_ids` of length `accepted`).
  - `walk(tok, parent, verify) -> list[int]`: the engine's rule (`csrc/engine_iq.cu:4187-4213`). Start at node 0; emit `verify[cur]`; move to the lowest-index child of `cur` whose token equals it; stop when there is none. Returns the emitted ids.
  - `streams(records) -> dict[int, list[int]]`: per prompt, the concatenated `out_ids`. `ValueError("prompt P step S: replay gives A, log says B")` when `walk` disagrees with a record's `out_ids`.
  - `oracle_len(cand_ids, truth) -> int`: `1 +` the number of leading positions j with `truth[j]` in candidate row j; at most 8. This is the best any re-ranking of the same candidates can accept with 8 nodes, since a chain along the target's own tokens is then the best tree.
  - `build_tree(cand_ids, scores, anchor, n_nodes=8, temp=1.25, decay=0.95, max_width=4) -> (tok, parent)`: best-first, as the engine's selector. `scores(parent_tok, depth) -> list[16]`. A child's probability is `p(parent) * decay * softmax(scores / temp)[k]`; repeatedly add the unused (node, k) of highest probability among nodes of depth under 7 with fewer than `max_width` children, ties to the lower node then the lower k.
  - `accepted_on(tok, parent, truth) -> int`: accepted length of a tree when the target emits `truth`.
  - `analyse(records, fit_prompts, eval_prompts, kill_pct=5.0) -> dict`; `ValueError` when the two prompt sets overlap. For each drafted round of an eval prompt whose stream has 7 more tokens after its start (`truth`): `baseline` is the logged `accepted`; `unary_sim` is `build_tree` on the logits alone; `bigram_sim[lam]` for `lam` in `(0.5, 1.0, 2.0)` adds `lam * log((c(parent, cand) + 1) / (c(parent) + 16))`, with counts from the streams of `fit_prompts`; `oracle` is `oracle_len`. Result keys: `rounds`, `lookup_rounds`, `tail_rounds`, `above_oracle_rounds`, the four means, `oracle_gain_pct` and `bigram_gain_pct` (against `baseline`, on the same rounds), `p8` (share of rounds with `accepted == 8`, the first input of N3), `miss_depth_hist` (8 bins: first position whose target token is outside the 16; bin 7 is none), `kill_pct`, `verdict`.
  - `verdict`: `no_data` when `rounds < MIN_ROUNDS` (500); else `drop` when `oracle_gain_pct < kill_pct`; else `keep`.
  - `analyse_dir(dir, kill_pct=5.0) -> dict`: `read_tree`, fit on odd prompt indices, evaluate on even ones.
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
def test_oracle_len(self):          # truth in rows 0 and 1, not 2 -> 3; in all 7 -> 8; not in row 0 -> 1
def test_build_tree_width_and_ties(self):   # equal scores: 8 nodes, root has 4 children, lowest k first
def test_build_tree_prefers_high_logit(self):
def test_bigram_moves_seen_pair_up(self):   # equal logits, pair (5, 9) seen in fit streams -> 9 is the first child of 5
def test_fit_and_eval_overlap_rejected(self):
def test_tail_and_lookup_rounds_counted_not_scored(self):
def test_baseline_above_oracle_counted(self):           # above_oracle_rounds == 1
def test_verdict_threshold(self):   # 600 rounds: gain 4.9 -> "drop", gain 5.0 -> "keep"
def test_verdict_no_data_under_500_rounds(self):
def test_cli_writes_result_and_exits_zero_on_drop(self):
```

- [ ] **Step 2: Run** `python -m unittest tests.test_amd_tree_oracle -v` (local). Expected: FAIL, module missing.
- [ ] **Step 3: Implement `tools/amd/tree_oracle.py`.**
- [ ] **Step 4: Run** again. Expected: 15 tests OK.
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
- Produces, in `q4amd`:
  - `HostAtomics::cas_relaxed(uint32_t* p, uint32_t expect, uint32_t desired) -> bool`, and the same member on `DeviceAtomics`.
  - `template <class A> int load_claim(TapeState* s, uint32_t* next_load, const TapeTask* loads, uint32_t n_loads)`: a LOAD task reuses `TapeTask`: `stage` is the stage that will use the bytes, `dep_stage` is its gate. Returns the index at `*next_load` when its gate stage is fully published (or is `TAPE_NO_DEP`) and the compare-and-swap succeeds; advances past loads whose own `stage` is already complete; returns -1 otherwise. It never waits. The gate bounds the bytes loaded ahead.
  - R12 tape constants and work: `R12_PAIRS = 64`, `R12_WIDE_TASKS = 320`, `R12_TASK_WORDS = 15360` (60 KiB; 320 tasks are 18.75 MiB, the spec's "20 MB of loads"). Stage `2p` is narrow (one task), stage `2p + 1` is wide and depends on it; the LOAD tasks of wide stage `s` are gated on stage `s - 2`. `uint32_t r12_wide(uint32_t stage, uint32_t item, const uint32_t* w, uint32_t n, uint32_t dep)` returns `sum(w[i] * (2*i + 1)) + dep * 0x9E3779B9u + stage * 0x85EBCA6Bu + item` (wrapping; order-free, so a workgroup may sum in any split). `uint32_t r12_narrow(uint32_t stage, const uint32_t* prev, uint32_t n_prev, uint32_t iters)` is `synth_task(stage, 0, prev, n_prev)` followed by `iters` rounds of `h = (h ^ (h >> 15)) * 0x2C1B3C6Du`.
  - Mailbox: `constexpr uint32_t MBOX_WORDS = 2304` (8 tokens x 16 rows x 72 B); `struct Mailbox { uint32_t req_seq, rep_seq; uint32_t ids[8]; uint32_t reply[MBOX_WORDS]; };`
    - `uint32_t mbox_word(uint32_t seq, const uint32_t* ids8, uint32_t i)`: the expected reply word.
    - `template <class A> void mbox_post(Mailbox* m, const uint32_t* ids8)`: writes the ids, then adds 1 to `req_seq` with release.
    - `template <class A> bool mbox_wait(Mailbox* m, TapeState* s, uint32_t seq, uint32_t max_polls, uint32_t* polls)`: true once `rep_seq >= seq` (then acquire); after `max_polls` polls sets `s->abort` and returns false.
    - `template <class A> uint32_t mbox_bad(const Mailbox* m, uint32_t seq)`: count of reply words that differ from `mbox_word`.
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
//   with no server, mbox_wait returns false after exactly max_polls polls and sets abort;
//   a reply filled for seq - 1 gives mbox_bad == MBOX_WORDS
```

- [ ] **Step 2: Commit and push** `git commit -m "Add failing load-ahead and mailbox tape tests"`. Verify (CI): `host-cpp` red.
- [ ] **Step 3: Implement** in `tape.hpp`.
- [ ] **Step 4: Commit and push** `git commit -m "Add load-ahead claim and host mailbox to the tape"`. Verify (CI): `host-cpp` green, the 20 runs and the ThreadSanitizer run included.

### Task 27: Tree log flag in the engine (CI)

**Files:**
- Modify: `csrc/amd/snap_trace.hpp`
- Modify (under `#ifdef Q4_AMD_HIP`): `csrc/engine_iq.cu` at the members `:758-767`, the round block `:4245-4291`, the flags `:4666-4699`, the warmup exchange `:4821-4829`
- Modify: `.github/workflows/amd.yml` (the "Cross-check trace and snapshot writers" step gains one line)
- Test: `tests/amd/test_snap_trace.cpp`, `tests/amd/test_engine_flags.sh`

**Interfaces:**
- Consumes: `tools/amd/tree_oracle.py` CLI (Task 24); the round's host values `draft_blk`, `h_tree_pin->parent`, `verify_ids`, `emitted`, `n_acc`, `T`, `is_tree_step`, `got_lookup`; `d_df_top16_i`, `d_df_top16_v`.
- Produces:
  - `TraceWriter::open(const std::string& dir, std::string& err, const char* name = "steps.jsonl")` and `void num(const char* key, long long v)`.
  - Engine flag `--trace-tree <dir>` (AMD build): one tree-log record per round of `generate_spec`, in the format above, written after the round's verify sync. `cand_*` are copied from the device with a synchronous copy, as `conf` is at `:4249`. It is independent of `--trace` and adds no kernel.
  - Errors before `eng.init`: a directory that cannot be opened exits 1 with the writer's message; sampling (`--temp` above 0 or `--allow-sampling`) exits 1 with `ERROR: --trace-tree needs greedy decoding`, because `verify_ids` is filled only on the greedy path.

- [ ] **Step 1: Write the failing tests.** `test_snap_trace.cpp`: `open(dir, err, "tree.jsonl")` writes that file and the default still writes `steps.jsonl`; `num("prompt", 3)` adds `, "prompt": 3`; `--emit <dir>` also writes a `tree.jsonl` of three records (`tree`, `linear`, `lookup`) whose `out_ids` satisfy the walk rule. `test_engine_flags.sh`: `--trace-tree /proc/nonexistent/x` exits 1 naming the path; `--trace-tree $tmp --temp 0.7` exits 1 with the greedy message; `--trace-tree $tmp --model /nonexistent` fails on the model. Workflow: after the existing cross-check, `python -m tools.amd.tree_oracle out --out out/tree.json` must exit 0.
- [ ] **Step 2: Commit and push** `git commit -m "Add failing tree log tests"`. Verify (CI): `host-cpp` and `hip-linux` red.
- [ ] **Step 3: Implement** the writer change and the engine flag.
- [ ] **Step 4: Verify (local)** `python -m unittest tests.test_nvidia_isolation -v`. Expected: OK.
- [ ] **Step 5: Commit and push** `git commit -m "Log speculative trees with --trace-tree"`. Verify (CI): all jobs green.

### Task 28: Next-layer router recall (local, then CI)

**Files:**
- Modify: `tools/amd/trace.py` (`round_stats`)
- Modify (under `#ifdef Q4_AMD_HIP`): `csrc/engine_iq.cu` at the router `:2998-3027`, the verify record `:4260-4269`, the flags `:4666-4699`, init `:2348`
- Test: `tests/test_amd_trace.py`, `tests/amd/test_engine_flags.sh`

**Interfaces:**
- Consumes: the router fields above; `matmul_iq(lw.moe_router, d_mixed, d_q8_2048, ...)` at `:2998`; `k_router_topk8_1bar_iq`; the host-copy pattern of `amd_hyper_copy` (`:817`).
- Produces:
  - Engine flag `--trace-router` (AMD build; exits 1 with `ERROR: --trace-router needs --trace-u` without it). On verify steps, at each layer `l < 39`, it applies `layers[l + 1].moe_router` to layer `l`'s router input into scratch buffers of its own and copies the predicted and the actual top-8 ids (`d_topk_ids`) to the host. The verify record gets `rr_hit` and `rr_act`. No existing buffer is written.
  - `trace.round_stats` adds `"router_recall"` (sum of `rr_hit` over sum of `rr_act`, `None` when no record carries them) and `"router_recall_per_layer"` (39 values, or `[]`).

- [ ] **Step 1: Write the failing tests.** `tests/test_amd_trace.py`:

```python
def test_router_recall(self):          # two verify steps, rr_hit [8]*39 and [4]*39, rr_act [10]*39 -> 0.6, per layer 39 x 0.6
def test_router_recall_absent(self):   # no rr fields -> None and []
```

`test_engine_flags.sh`: `--trace $tmp --trace-router` exits 1 with the message above.
- [ ] **Step 2: Run** `python -m unittest tests.test_amd_trace -v` (local). Expected: the two new tests FAIL.
- [ ] **Step 3: Implement** `round_stats`, then the engine flag.
- [ ] **Step 4: Run** the local test and `python -m unittest tests.test_nvidia_isolation -v`. Expected: OK.
- [ ] **Step 5: Commit and push** `git commit -m "Record next-layer router recall in the step trace"`. Verify (CI): all jobs green.

### Task 29: Prefill elision flag for the N5 equality test (CI)

**Files:**
- Modify (under `#ifdef Q4_AMD_HIP`): `csrc/engine_iq.cu`, after `k_qsa_idx_tail_commit` in the QSA block (`:2889-2892`), and the flags `:4666-4699`
- Test: `tests/amd/test_engine_flags.sh`

**Interfaces:**
- Produces: engine flag `--pf-elide-last` (AMD build). In a prefill chunk that is not the last (`!is_verify && !run_lm_head`), layer 39 stops once its K, V and indexer keys are stored: the layer loop breaks there, so its attention, output projection and MoE do not run. The last chunk and every decode step run in full. This is N5 at chunk granularity, which is enough to test that nothing persistent reads the skipped outputs; the per-token form belongs to the Phase 2 prefill tape.
- `--pf-elide-last` with `--dump-expert-profile` exits 1 with `ERROR: --pf-elide-last cannot be used with --dump-expert-profile` (the profile would miss layer 39).

- [ ] **Step 1: Write the failing test** in `test_engine_flags.sh`: the refusal above; `--pf-elide-last --model /nonexistent` fails on the model.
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
- Consumes: `load_claim`, `r12_wide`, `r12_narrow`, the R12 constants, `tape_claim`, `tape_wait`, `tape_publish`, `stream_sum`.
- Produces check `r12`:
  - Part 1: buffers of 4, 16, 64 and 128 MiB; each is filled, read once, then read five more times back to back. `metrics`: `gbps_first_<mib>`, `gbps_second_<mib>` (median of the five). Record only.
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
  - `metrics`: R1b's, plus `mbox_bad`, `mbox_polls` (median, p99, max), `us_per_poll` (from a calibration launch), `wait_us_p99`, `serve_us` (median, p99).
  - Pass: R1b's rule, and `mbox_bad == 0`, and `wait_us_p99 <= 100`.
  - The mechanism that keeps the device from reading a stale `rep_seq` is stated in one comment line and in the commit message, as Task 22 did for stage data.

- [ ] **Step 1: Write the failing test**: `--list` prints `r0 r1 r1b r1m r2 r3a r3b r4 r5 r5n r11 r11c r12`; `--check r1m --minutes 0` exits 2 with the existing `--minutes` message; with no device `--check r0,r1m` prints a refused line.
- [ ] **Step 2: Commit and push** `git commit -m "Add failing R1m CLI test"`. Verify (CI): `hip-selftest` red.
- [ ] **Step 3: Implement** the kernel and the check.
- [ ] **Step 4: Commit and push** `git commit -m "Add persistent-kernel mailbox check R1m"`. Verify (CI): all jobs green; `k_amd_tape_mbox` has zero scratch.

### Task 33: Home runs `tree-log` and `experiments` (local, then home)

**Files:**
- Modify: `tools/amd/run.py`, `docs/amd/HOME_RUNS.md`
- Test: `tests/test_amd_run_subcommands.py`

**Interfaces:**
- Consumes: `tree_oracle.analyse_dir`; `trace.compare`, `trace.read_trace`, `trace.round_stats`, `trace.read_snapshot_header`; `Run`, `_engine`, `_engine_files`, `_engine_args`, `_tool`, `_tokenize`, `_checks`, `_grep`, `_suite`; the flags of Tasks 27 to 29; the checks of Tasks 30 to 32.
- Produces, registered in `SUBCOMMANDS`. `ENGINE` is as in the Phase 0-1 plan. `--quick` applies to both.

| Subcommand | Steps | `results` and pass rule |
|---|---|---|
| `tree-log` | `code`: `eval_accuracy --suite humaneval --configs CUSTOM --mode dflash2` with engine args `--max-seq 65536 --trace-tree <run>/tree_code` (`--he-limit 20` with `--quick`). `chat`: `ENGINE --max-seq 65536 --max-new 512 --mode both --trace-tree <run>/tree_chat` on the suite's 4 `prose` prompts, with the tokenizer's stop ids as `r9` passes them. Then `oracle_code` and `oracle_chat`: `tree_oracle.analyse_dir` | `code` and `chat`: the analyser's result with its source; `humaneval_solved`; `parity` (the chat `[PARITY]` lines); `verdict` is the code verdict. Failed when a step exits non-zero, `tree.jsonl` is missing or empty (`engine build predates --trace-tree`), the analyser raises, or a parity line is not `0-DIFF PASS`. A `drop` verdict is not a failure |
| `experiments` | `selftest`: `--check r0,r5n,r11c,r12`. N5: one prompt of about 10K tokens (as `gate-a` builds it), run twice with `ENGINE --max-seq 65536 --mode nospec --max-new 8 --pf-chunk 2048 --trace <d> --snap-save <f> --snap-at 1`, the second with `--pf-elide-last`; then `trace.compare(..., exact=True)` and the two snapshots' section hashes. N1: `ENGINE --max-seq 65536 --max-new 128 --mode dflash2 --trace <d> --trace-u --trace-router` on the 16 suite prompts, then `round_stats`. Last, `selftest_r1m`: `--check r1m --minutes 30` (2 with `--quick`) | `checks` (one entry per check); `n5`: `{"equal", "first_diff", "snapshot_equal"}`; `router`: `{"recall", "per_layer", "rounds"}`; `verdicts`: `n5` is `keep` when both are equal, `n1_expert` is `drop` under 0.80, `n1_tape`, `n2`, `n4`, `n8` from `meets_25pct`, the R1m pass, `meets_1p6x` and `within_rate`; `errors` per experiment. Without a passing R0 the run stops as `risk` does. Otherwise every experiment runs even if an earlier one failed. Failed when a check line is missing (`selftest build predates r12`), a check reports `pass: false`, or an experiment's step exits non-zero; `failed_step` is the first |

- Required config keys: `tree-log` needs `ENGINE_KEYS + ["tokenizer_dir"]`; `experiments` needs those and `selftest_exe`.
- `docs/amd/HOME_RUNS.md`: under "Get the Windows build", one line that steps 8 and 9 need an artifact built after this addendum. Under "Steps, in order":
  - `8. python -m tools.amd.run experiments --config home.json`. New risk checks, the prefill equality test and router recall, then a 30-minute mailbox soak. Use the desktop normally during the soak. `--quick` shortens it to 2 minutes.
  - `9. python -m tools.amd.run tree-log --config home.json`. Logs every speculative tree on HumanEval and the chat prompts, then scores them offline.

- [ ] **Step 1: Write the failing tests** (engine and selftest doubles as in the file; the engine double writes a fixture `tree.jsonl` when it sees `--trace-tree`)

```python
class TreeLog(EngineBase):
    def test_tree_log_reports_both_sets(self):          # status ok; results["code"]["verdict"] present; humaneval_solved read
    def test_tree_log_drop_is_not_a_failure(self):      # verdict "drop", status ok
    def test_tree_log_old_engine_fails_at_code(self):   # double writes no tree.jsonl -> failed_step "code", error mentions "predates"
    def test_tree_log_replay_error_fails_oracle(self):  # corrupt fixture -> failed_step "oracle_code"
    def test_tree_log_chat_parity_diff_fails(self):
    def test_tree_log_quick_limits_humaneval(self):     # argv has ["--he-limit", "20"]
class Experiments(EngineBase):
    def test_experiments_records_checks_and_verdicts(self):
    def test_experiments_old_selftest_fails_at_selftest(self):   # double exits 2 "unknown check" -> failed_step "selftest"
    def test_experiments_stops_without_r0(self):
    def test_experiments_n5_mismatch_is_a_drop(self):   # status ok, verdicts["n5"] == "drop"
    def test_experiments_router_below_80_is_a_drop(self):
    def test_experiments_continues_after_one_crash(self):   # router step exits 3 -> errors["router"] set, r1m still ran, failed_step "router"
    def test_experiments_quick_runs_r1m_two_minutes(self):
    def test_experiments_check_false_fails(self):       # r12 pass false -> failed_step "selftest"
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
- **33** needs 24 and 28 (it imports them); it tests against doubles, so it can run beside 29 to 32.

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
- R1m measures wait in polls times a calibrated poll length, since the device has no clock.
