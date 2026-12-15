# Home runs on the RX 7900 XTX (Phase 1)

Each command writes one folder under `benchmarks/a2a_rx7900xtx_heretic_v2_ud_iq4xs/`. Send that folder back after each step, zipped.

## What you need

- Windows 11, RX 7900 XTX with a current AMD Adrenalin driver.
- Microsoft Visual C++ 2015-2022 x64 redistributable.
- A checkout of branch `amd/7900xtx-design` (the `tools/amd` scripts run from it).
- Python 3 with `tokenizers` and `jinja2`; `numpy` too for step 7.
- Your Heretic-v2 files: the UD-IQ4_XS trunk GGUF and the PLE GGUF.
- The DFlash2 drafter `iq3_xxs/dflash2_q4.q4iq` and the `tokenizer-compat/` folder from the qwen4_fast weights (`python tools/download_weights.py --track ud_iq4_xs --resolve-only` shows where they go; the full download also fetches a large packed model you do not need).
- Your Strata launch script, unchanged.
- Step 7 only: a `llama-quantize` build that knows `--tensor-type`, the `COPY` type and the `qwen4exp` architecture.

## Get the Windows build

1. On GitHub: Actions, workflow **AMD**, the newest green run on `amd/7900xtx-design`, artifact `qwen4-fast-amd-windows-x64`. Or: `gh run download <run-id> --repo roundpilot/qwen4_fast_amd -n qwen4-fast-amd-windows-x64 -D C:\qwen4`.
2. Unzip it to one folder, for example `C:\qwen4`, and keep the files together (the DLLs and the `rocblas` and `hipblaslt` folders must stay next to the programs).
3. Check `SHA256SUMS.txt` against the files. `BUILD_INFO.txt` names the commit and the ROCm toolchain.

If no artifact is available, build at home with `scripts/amd/build_home.ps1 -HipPath <ROCm folder>` (needs the AMD HIP SDK and VS 2022 Build Tools).

## Config

Copy `tools/amd/home_config.example.json` to `home.json` and fill in your paths. Paths with spaces are fine. The `gate_b` numbers are the quality bar; the two agreement numbers are still a proposal.

## Steps, in order

1. `python -m tools.amd.run check-model --config home.json`. No GPU needed. Confirms both GGUFs load and reports the PLE table type.
2. `python -m tools.amd.run risk --config home.json`. Risk checks R0 to R5 and R11, then the 30-minute persistent-kernel soak R1b. During R1b keep the display on the XTX, play a video and use the desktop normally. `--quick` runs R1b for 2 minutes.
3. `python -m tools.amd.run ref-smoke --config home.json`. Reference engine: loads, determinism, expert counts per round, the routing profile, prefill at 64K to 246K.
4. `python -m tools.amd.run r9 --config home.json`. Drafter acceptance on Heretic-v2 for chat, code and a 128K prompt.
5. `python -m tools.amd.run h2h --config home.json --strata-only --sanity-llama`. Strata baseline with your launch script.
6. `python -m tools.amd.run gate-a --config home.json`, then `python -m tools.amd.run gate-b --config home.json`. Exactness and quality on the reference. The first `gate-b` downloads HumanEval and GSM8K from GitHub.
7. `python -m tools.amd.run mixed-plan --config home.json --share 0.42 --profile <step 3 folder>\heretic_v2.q4ep`, run the `llama-quantize` command it prints, then `python -m tools.amd.run mixed-plan --config home.json --verify --layers <that plan folder>\layers.json`, then `python -m tools.amd.run gate-b --config home.json --track mixed --baseline <the step 6 gate-b folder>`.

## Good to know

- Nothing here changes Windows, driver or registry settings. Never raise `TdrDelay` to make a step pass.
- The tools stop only the processes they started. If your Strata launch script detaches the server, `h2h` stops with an error instead of killing it.
- A failed step still leaves its folder with `summary.json` naming the step; send it back the same way.
- Numbers from these runs are reference-path results, not the fast engine.
