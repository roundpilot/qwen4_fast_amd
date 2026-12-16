# Home runs on the RX 7900 XTX (Phase 1)

Each command writes one folder under `benchmarks/a2a_rx7900xtx_heretic_v3/`. Send that folder back after each step, zipped.

## What you need

- Windows 11, RX 7900 XTX with a current AMD Adrenalin driver.
- Microsoft Visual C++ 2015-2022 x64 redistributable.
- A checkout of branch `amd/7900xtx-design` (the `tools/amd` scripts run from it).
- Python 3 with `tokenizers` and `jinja2`; `numpy` too for step 7.
- Your Heretic-v3 files from https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF: the UD-IQ4_XS pair (trunk `...-00001-of-00002.gguf` and table `...-00002-of-00002.gguf`), and the GSQ-RCO-IQ3_XXS pair (15.5 GB trunk; its table is the same IQ4_NL file). Run `check-model` on each trunk.
- The DFlash2 drafter `iq3_xxs/dflash2_q4.q4iq` and the `tokenizer-compat/` folder from the qwen4_fast weights (`python tools/download_weights.py --track ud_iq4_xs --resolve-only` shows where they go; the full download also fetches a large packed model you do not need).
- Your Strata launch script, unchanged.
- Step 7 only: a `llama-quantize` build that knows `--tensor-type`, the `COPY` type and the `qwen4exp` architecture.

## Get the Windows build

1. On GitHub: Actions, workflow **AMD**, the newest green run on `amd/7900xtx-design`, artifact `qwen4-fast-amd-windows-x64`. Or: `gh run download <run-id> --repo roundpilot/qwen4_fast_amd -n qwen4-fast-amd-windows-x64 -D C:\qwen4`.
2. Unzip it to one folder, for example `C:\qwen4`, and keep the files together (the DLLs and the `rocblas` and `hipblaslt` folders must stay next to the programs).
3. Check `SHA256SUMS.txt` against the files. `BUILD_INFO.txt` names the commit and the ROCm toolchain.

If no artifact is available, build at home with `scripts/amd/build_home.ps1 -HipPath <ROCm folder>` (needs the AMD HIP SDK and VS 2022 Build Tools).

Steps 8 and 9 need an artifact built after the Phase 1b collectors addendum; an older build stops them at the `caps` step.

Steps 10 and 11 need the CI artifact built after revision 3 of that addendum, and `probes.json` must stay next to the programs. A folder built at home with `build_home.ps1` has no `probes.json`, so `day-one` then fails at `probes`, with every other verdict still listed.

Steps 12 to 17 need an artifact with the fast path (`--caps` lists `fast`); an older build stops them at the `caps` step.

## Config

Copy `tools/amd/home_config.example.json` to `home.json` and fill in your paths. Paths with spaces are fine. The `gate_b` numbers are the quality bar; the two agreement numbers are still a proposal.

## Steps, in order

1. `python -m tools.amd.run check-model --config home.json`. No GPU needed. Confirms both GGUFs load and reports the PLE table type.
2. `python -m tools.amd.run risk --config home.json`. Risk checks R0 to R5 and R11, then the 30-minute persistent-kernel soak R1b. During R1b keep the display on the XTX, play a video and use the desktop normally. `--quick` runs R1b for 2 minutes.
3. `python -m tools.amd.run ref-smoke --config home.json`. Reference engine: loads, determinism, expert counts per round, the routing profile, prefill at 64K to 246K.
4. `python -m tools.amd.run r9 --config home.json`. Drafter acceptance on Heretic-v3 for chat, code and a 128K prompt.
5. `python -m tools.amd.run h2h --config home.json --strata-only --sanity-llama`. Strata baseline with your launch script.
6. `python -m tools.amd.run gate-a --config home.json`, then `python -m tools.amd.run gate-b --config home.json`. Exactness and quality on the reference. The first `gate-b` downloads HumanEval and GSM8K from GitHub.
7. 3-bit track: set `mixed_trunk_gguf` to the v3 GSQ-RCO-IQ3_XXS trunk and run `python -m tools.amd.run gate-b --config home.json --track mixed --baseline <the step 6 gate-b folder>`. Only if that fails the quality bar, build a mixed track instead: `python -m tools.amd.run mixed-plan --config home.json --share 0.42 --profile <step 3 folder>\heretic_v3.q4ep`, run the `llama-quantize` command it prints, then `python -m tools.amd.run mixed-plan --config home.json --verify --layers <that plan folder>\layers.json`, then `python -m tools.amd.run gate-b --config home.json --track mixed --baseline <the step 6 gate-b folder>`.
8. `python -m tools.amd.run experiments --config home.json`. Checks first that the build has the new flags and checks. Then new risk checks, the prefill equality test and router recall, then a 30-minute mailbox soak. Use the desktop normally during the soak. `--quick` shortens it to 2 minutes.
   The mailbox soak now reads the PLE file and holds 8 GiB of RAM; use the desktop normally, with a browser and a video open, and the display on the XTX.
9. `python -m tools.amd.run tree-log --config home.json`. Logs every speculative tree on HumanEval and the chat prompts, then scores them offline.
10. `python -m tools.amd.run day-one --config home.json`. No model needed. About fifteen minutes. It ends with a memory sweep that fills the card on purpose, so the desktop may slow down for a few seconds. Run it once on an idle desktop and once with a browser and a 4K video playing, and send both folders. `--no-paging` skips the sweep.
11. `python -m tools.amd.run offline --config home.json`. Logs HumanEval and the chat prompts with extra fields, runs one 250K-token prompt, then scores everything offline. No number from this run is a speed. Set `iq3_gguf` in `home.json` to the GSQ-RCO-IQ3_XXS trunk; the entropy score reads it, or `trunk_gguf` when it is not set.
12. `python -m tools.amd.run fast-kernels --config home.json`. Every fast-path kernel against its host reference, then frame pacing for six kernel lengths; keep a video playing. `--quick` shortens the pacing test.
13. `python -m tools.amd.run fast-smoke --config home.json`. The fast path follows the reference for four tokens on a short, a 2K and an 8K prompt; logits, every layer, the saved state and VRAM against the plan are compared.
14. `python -m tools.amd.run fast-invariance --config home.json`. The same 64 tokens at windows of 1 to 16 and as three trees, below and across position 2,051; every result must match.
15. `python -m tools.amd.run fast-replay --config home.json`. The fast path follows the reference and its drafter over the Gate A prompts and from 128K and 246K snapshots. `--quick` runs the short prompts only.
16. `python -m tools.amd.run fast-prefill --config home.json`. Chunked prefill against the same 2K and 20K prompts fed one token at a time, then against the reference on 2K. The 20K leg takes a few minutes; `--quick` skips it.
17. `python -m tools.amd.run gate-a --config home.json --path fast`, then `gate-b` with `--path fast`. Exactness and quality on the fast path.

## Good to know

- Nothing here changes Windows, driver or registry settings. Never raise `TdrDelay` to make a step pass.
- The tools stop only the processes they started. If your Strata launch script detaches the server, `h2h` stops with an error instead of killing it.
- A failed step still leaves its folder with `summary.json` naming the step; send it back the same way.
- Numbers from steps 1 to 11 are reference-path results, not the fast engine. Steps 12 to 17 run the fast path.
