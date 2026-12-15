# qwen4_fast IQ engine on AMD Radeon RX 7900 XTX: design

Date: 2026-12-14, revision 4 (third Gemini review folded in; the owner allows lighter weights, section 9.5). Status: design, no product code yet. Audience: the engineer who plans and builds the port.

Labels used throughout:

- **[Owner]** decided by the owner. Do not reopen.
- **[Call]** decided by the assistant. The owner can overrule; the builder should not without a measured reason.
- **[Builder]** left to the builder.
- **Proven / Derived / Hypothesis** on every performance statement. Proven = measured, with a log in this repo (NVIDIA) or a method and code in a public source (other engines on this card, via the survey [S9]). Derived = arithmetic from model dimensions, code or logs. Hypothesis = not measured anywhere.

No number in this document is a measurement of this engine on AMD. Every such figure is a target or an estimate and must not be quoted as a result (AGENTS.md Gate B).

---

## 1. Intent

Run the owner's model, Qwen4-35B-A3B-Uncensored-Heretic-v3, on the owner's RX 7900 XTX under native Windows, two to three times faster than the owner's tuned Strata setup, for coding and chat, at the context lengths the owner actually uses (256K and more), with no quality loss that has not been measured and accepted.

Why this engine: on an NVIDIA card of the same memory bandwidth it already beats Strata on identical weights at short context (RTX 3090, 936 GB/s: 428 vs 313 tok/s on the 16-prompt suite, `README.md`). Its speed comes from algorithms (exact speculative decoding with tree verify, grouped MoE, chunked GDN). Every public engine runs this model family at 82 to 96 tok/s without speculation on this card, against a bandwidth floor near 3 ms per token; all lose a factor of three to four to per-kernel overhead [S9]. That overhead is what this design removes.

What this revision adds, plainly: the owner's baseline sits at long context with a 4-bit KV and a tuned drafter, and long context is where this engine has the least evidence. Section 7.5 says how far today's levers reach there.

## 2. Goals

0. **[Owner, non-negotiable, 2026-12-15]** Floor: the qwen4_fast RTX 4090 page (24 GB, sm_89), on the same 3-bit IQ3_XXS track and the same prompts:

   | Metric | Floor on the 7900 XTX |
   |---|---|
   | HumanEval-164 average with DFlash2 | 780 tok/s |
   | Raw decode (T=1) | 178 tok/s |
   | Peak output | 1,230 tok/s |
   | Prompt prefill (2K) | 12,069 tok/s |
   | Max context | 1M (4-bit KV) |
   | HumanEval-164 solved | 148/164 or better |
   | Gate A | 164/164 0-diff |

   The RTX 4080 page (151 / 615 / 780 tok/s, prefill 6,974, 256K) is the comparison below it, not a target. The owner asks for new techniques, designed by Fable and Gemini, to reach this floor. Prefill is the hardest item: the 4090 has about five times the XTX's INT8 matrix rate.
1. **[Owner]** +100% to +200% over the owner's Strata setup (section 10.4 defines it exactly: decode 171 to 224 tok/s, prefill 2,000 to 2,430 tok/s). The multiple is computed against a Strata run in the same session with the owner's exact configuration. The absolute aim from the first brief stands beside it and is not lowered by a weak Strata run: decode 420 to 630 tok/s, prefill 4,800 to 7,200 tok/s.
2. **[Owner]** The multiple must hold at 256K context and beyond; 512K must work.
3. **[Owner]** The workload is coding and chat. The multiple is judged on those categories (mapping in 10.4); every category is still reported.
4. **[Owner, 2026-12-15]** The model is OS-Software's Qwen4-35B-A3B-Uncensored-Heretic-v3 (https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF), replacing v2: Strata runs its UD-IQ4_XS file; this engine's main track is its GSQ-RCO-IQ3_XXS file (the floor's format, MTP layer kept) once it passes Gate B against the v3 UD-IQ4_XS file. The owner's Strata numbers (171-224 decode, 2,000-2,430 prefill) were measured on v2; 10.4 re-measures Strata on v3 in the same session. Strata keeps the owner's file. This engine may differ from it only by a lighter track that has passed Gate B under the owner's quality bar; such a track counts toward the multiple and is named in every claim (9.5).
5. Gate A holds on AMD: greedy `--mode dflash2` and `--mode hybrid` match `--mode nospec` token for token, including at 256K and 512K.
6. Gate B holds on AMD.
7. One Windows executable, `qwen4_fast_amd.exe`, speaking the existing `--serve-stdin` protocol; `tools/serve.py` drives it through `--engine-cmd` (tool changes in 10.6).
8. **[Call]** The NVIDIA build keeps compiling and behaving exactly as today.

## 3. Non-goals

- Blackwell engine (`csrc/engine.cu`) and Metal engine. Not touched.
- Other AMD cards, RDNA2, RDNA4, Linux, WSL, multi-GPU. gfx1100 on Windows only. **[Owner]** for the platform.
- **[Owner, 2026-12-15]** Supported cards: every gfx1100 card runs the same build; the RX 7900 XTX is the target and the only card measured. RX 7900 XT (20 GB, 84 CUs, 800 GB/s): 3-bit track only (the 4-bit file does not fit), shorter context held in VRAM, longer context only through the planned host-RAM KV tier and at lower speed; expect it slower than the XTX (not measured). Radeon PRO W7900 (48 GB): runs, with room for 1M in VRAM. RX 7900 GRE (16 GB): does not fit. The engine sizes the KV cache from free VRAM at startup and never relies on Windows (WDDM) paging, which would silently move memory to system RAM at a fraction of the speed.
- **[Owner]** Vision. Strata runs the mmproj on the CPU, so it does not touch GPU speed. May be added later.
- CPU execution of experts (the AVX2 pool and doorbell in `cpu_moe_iq.hpp`). **[Call]** Cold experts read by the GPU from page-locked host memory are a different thing and remain a fallback at 512K (9.3).
- All 13 GGML formats on the fast path. It covers the formats in the owner's GGUF and in the `iq3_xxs` track, nothing else until asked.
- Context above 512K, `--cvec`, prefix-cache changes, installer and `deploy.ps1` work, release packaging. Later, if asked.
- A general CUDA-to-HIP portability layer. See section 6.

## 4. Anti-goals

The port has failed, even if it runs, when any of these is true:

- A speed number was reached by changing weights, activation precision, KV precision, attention or sampling without a Gate B run that meets the owner's threshold (10.2).
- The speedup is quoted against a Strata run from another session, a Strata run without the owner's exact flags or file, different prompts or context, or with this engine on weights that are neither the owner's file nor a Gate-B-approved track named in the claim.
- The speedup is quoted at short context only, or is carried by edit or JSON prompts while chat or code fall short.
- A number in a doc or commit has no saved log from the 7900 XTX, or mixes runs from different days, drivers or binaries.
- Gate A passes only because the nospec path was made slower or different, or passes on a board smaller than the NVIDIA one.
- The fast path can no longer be compared with the on-card reference.
- The NVIDIA build regresses, or upstream merges become manual work.
- The engine needs a registry or driver setting changed (for example `TdrDelay`) to stay alive, or it can hang or reset the display driver.

## 5. Constraints

**Hardware [Owner].** RX 7900 XTX: gfx1100, RDNA3, 24 GB GDDR6, about 960 GB/s, 96 MB Infinity Cache, 96 compute units, wave32, WMMA 16x16x16 for FP16, BF16, IU8 and IU4, no FP8 or FP4. Home PC: Ryzen 7 9800X3D (8 cores, 96 MB L3), 32 GB RAM.

**Platform [Owner].** Native Windows 11 with AMD's HIP SDK for Windows. AMD lists the 7900 XTX (gfx1100) as supported for runtime and SDK in 7.1.1 and 7.2 [S1]. Not WSL.

**Toolchain [Owner].** If CI cannot build the Windows executable, the owner installs the HIP SDK and VS Build Tools on the home PC and builds there with a script.

**Model [Owner].** Heretic-v3 is an abliterated fine-tune, not the official model. Consequences:

- The DFlash2 drafter was trained against the official model. Its acceptance on Heretic-v3 is unknown, and the whole decode budget rests on it (R9).
- The repo has no quality baseline for this model. The on-card reference path sets it (10.2).
- Loading: the repo already packs an abliterated community GGUF for the `iq3_xxs` track (`docs/SAFETY.md:35`) and a UD-IQ4_XS GGUF for the 4-bit track (`benchmarks/a2a_rtx3090_longtasks/pack_ud_iq4xs.log`), and can read a GGUF trunk directly with `--iq-model` (`docs/gguf-trunk.md`, tested on IQ3_XXS). **[Call]** Load the owner's GGUF directly, so both engines read the same bytes. This is a Phase 0 check that needs no GPU: run the loader's host side and `tools/pack_gguf_iq.py` on the file and confirm every tensor name and type is accepted. `pack_gguf_iq.py` strips `blk.40` (the MTP layer); the direct loader must tolerate it.
- The owner's PLE table (11.5 GB on disk) is used as it is with `--ple-gguf`, if its type allows. The loader accepts only IQ4_NL, Q8_0 and BF16, with `per_layer_token_embd.weight` as the first tensor (`ple_table_iq.hpp:180-187`). A "Q4" table of this size is either IQ4_NL or Q4_0; both are 72 bytes per row. Phase 0 reads the file's header to find out. If it is Q4_0, **[Call]** Q4_0 row decoding is added to the loader, the lookup kernel and the CPU row check on both paths, so the file stays the same one Strata reads; converting the table is not done.

**HIP facts that shape the design.**

- `warpSize` is 32 on gfx10 and later; wave64 is not supported by the HIP runtime [S2].
- The `_sync` shuffles take 64-bit masks in HIP, and `__ballot` returns 64 bits [S2]. **[Call]** Shuffles map to the plain forms.
- WMMA: one wave computes one 16x16x16 tile. Peak rates on the 7900 XTX are 512 operations per clock per CU for FP16, BF16 and IU8, and 1,024 for IU4 [S3]. INT8 is no faster than FP16 here, unlike NVIDIA tensor cores. Layouts and builtin signatures are in [S9] F6.
- Integer dot products: `__builtin_amdgcn_sudot4` gives `v_dot4_i32_iu8` on gfx11 [S4]; llama.cpp uses it as its `__dp4a` on RDNA3 [S9] F3.
- Launch cost: 2.1 to 2.8 µs of GPU time per kernel on gfx1100 (Proven, Linux, [S9] F1). On Windows the HIP runtime has no direct dispatch, so it is higher; `hipGraphLaunch` of a large graph blocked the host 0.7 to 0.9 ms on another Radeon, and `AutoFreeOnLaunch` makes every launch wait for the stream to drain ([S9] F5).
- On Windows a host thread that only reads memory never makes the driver flush; waiting is done on an event ([S9] F5).
- The GPU drops its clock when it sees idle gaps between bursts ([S9] F13, Linux).
- Caches: L0 and GL1 are not coherent across workgroup processors on gfx1100 (review finding; not verified against AMD documentation). Data handed from one workgroup to another inside one kernel needs explicit care (D1).
- Mapped host memory (`hipHostMalloc` mapped, `hipHostRegister`) is documented [S7]. The owner's Strata setup uses a 2 GB page-locked expert complement on this very card and OS, which is evidence that GPU-readable pinned memory works under Windows HIP; it is still checked first (R3a).
- AMD's 7.1.1 notes list intermittent crashes and TDRs on RX 7000 cards in long library runs [S1]. Strata disables one asynchronous feature on Windows HIP because it reset the display driver on an XTX ([S9] F5).

**WDDM.** A GPU submission that runs longer than the timeout (2 s by default [S8]) resets the device. No kernel may run longer than 250 ms. **[Call]** When experts are not resident and not reachable quickly, Strata fell to 8.8 to 15 tok/s on this card ([S9] F5).

**Host memory.** 32 GB. Page-locked: about 1.5 GiB in the default plan, 3.5 GiB in the fallback of 9.3. The 10.73 GiB PLE table is not pinned by default.

**No AMD GPU until home testing [Owner].** The dev laptop is ARM64 Windows with no AMD GPU and no x64 HIP toolchain. All work before home testing is compile-only plus host-side tests.

**Repo gates.** Gate A, Gate B, zero register spills on hot kernels, measured numbers only with logs in `benchmarks/`. AMD forms are in section 10.

## 6. Architecture

### 6.1 Full rewrite or reuse the host side

**[Owner]** Reuse the host side; write the AMD GPU side fresh.

Reasoning:

- The host side has no speed in it and a lot of correctness: GGUF loading, PLE row decoding, the speculative control loop (draft, tree, suffix lookup, accept, commit), exact sampling and rejection sampling, the stdin protocol, and the eval and bench tools.
- The GPU side holds all the speed and is shaped by NVIDIA: about 125 kernels, roughly 20 launches per layer and about 850 per token behind CUDA Graph replay; weight tiles laid out for `mma.sync` m16n8k32; split-K accumulation orders chosen for 82 SMs. Strata's AMD build is exactly such a translation (CUDA sources through a `hip_compat` shim) and it is the baseline to be doubled [S9].
- There is no NVIDIA card at home. The only exact oracle on the target hardware is a slow, translated build of the existing engine. Translation is done once, as the reference, and never tuned.

Why not another base **[Call]**:

- **llama.cpp** runs the model family as an op-by-op graph: about 2,450 kernels per token on this card, 82 to 96 tok/s. It has MTP drafting but no tree verify, and DFlash2 for this model is an open PR.
- **hipfire** is closest in spirit, but its route for this model is an unmerged draft and it uses its own weight format, so "same GGUF for both engines" would be lost.
- **Strata** is the thing being beaten.
- What is taken from them: kernels and layouts from hipfire (Apache-2.0, some files MIT; its NOTICE travels with any copied file) and llama.cpp (MIT); MTP semantics from llama.cpp or Strata (both MIT) if D10 is built. Caminus and hipEngine are AGPL: ideas only. Stock llama.cpp HIP on the same GGUF is an independent check on the card (10.1).

### 6.2 Layout and the weight-layout decision

| Piece | Where | Notes |
|---|---|---|
| Compat header | `csrc/amd/compat_hip.hpp` | **[Owner]** Compile-time only. Host plumbing and trivial device intrinsics (6.3). Zero runtime cost. No hot kernel goes through it on the fast path. |
| Reference path | `csrc/engine_iq.cu` and its includes, compiled by `hipcc` through the compat header | Translation. Slow is fine. Never optimised. |
| Fast path | new files under `csrc/amd/` (step orchestration and RDNA3 kernels) | Fresh code. |
| Seam | every place `engine_iq.cu` runs a model step | Under `#ifdef` for the AMD build these call the AMD step functions; a start-up flag selects reference or fast for the process. The NVIDIA build sees no change. |
| Selftest binary | `csrc/amd/selftest_amd.cpp` | The risk checks of section 11. |

**One weight layout per process [Call].** At load the CUDA engine repacks dense tensors into its tile format and experts into super-tiles (`kernels_iq_w4.cuh:24-103`, repack at `engine_iq.cu:1058`). A second, RDNA3-native copy of 16 GiB of experts cannot sit beside it in 24 GB. Three options were weighed:

- (a) The fast path consumes the reference's tiles. Rejected: those tiles are the NVIDIA shape the owner asked not to inherit.
- (b) Reference and fast run as separate processes, each with its own layout, and are compared offline. **Chosen.**
- (c) One process that repacks reference tiles per layer on demand. Rejected: about a second per token; Gate A and B on the reference would take days.

What (b) means:

- The process-wide flag picks the path. The reference process and the fast process never hold weights together.
- **Step traces.** Both paths can write, per step: input ids and positions, output ids, top-64 logits, and a hash of each persistent state buffer.
- **Snapshots.** Both paths can save and load the full persistent state in one shared format: what `prefix_cache.cuh` already saves (GDN state and conv state, PLE state, indexer tail, drafter caches) plus the QSA KV and indexer keys. Sizes: the prefix-cache part alone is 73 MiB; a full snapshot is about 120 MiB at 8K with 4-bit KV (160 MiB at 8-bit), 1.6 GiB at 256K and 3.0 GiB at 512K. Long-context replay therefore uses a handful of snapshots, short-context replay many.
- **Replay.** The fast process loads a snapshot written by the reference, runs the same step, and its outputs are compared with the reference's trace. Errors cannot accumulate, so a tolerance is meaningful (10.1).
- **Per-layer outputs on request.** A trace can also carry the hidden state after each layer for a chosen step. That localises a difference to a layer without ever loading two layouts. There is no in-process dual-layout mode.
- Cost: the snapshot and trace code (small, host side plus two copy kernels), disk space, and no live side-by-side on the full model.

The seam must cover all of these, or a gate silently tests the wrong path:

- every launch in `generate_nospec` and the speculative loop: linear windows of 1 to 8, tree windows of 4, 6 and 8, lookup bursts of 16 to 128, and commit for every accepted length including the direct commit above 8;
- the prefill chunk body, including the drafter context commit it calls (`dflash2_commit_ctx`, `engine_iq.cu:3415`);
- `dump_logits` (`engine_iq.cu:4048`), which calls `forward_target_body` and `matmul_iq` directly;
- the sampling head (`engine_iq.cu:3955`, `k_logits_topk64_stage1/2`). `tools/serve.py` may route even greedy requests through it; the builder checks which path a temperature-0 request takes and makes that one fast;
- the whole draft step (`dflash2_draft_body`, `engine_iq.cu:3103`) with its selectors (`k_df_selector_*`), which decide the verify length on the GPU;
- `profile_step_latency`.

Rules for the fast path:

1. **Persistent state has one format, shared with the reference**, so snapshots interchange and `prefix_cache.cuh` keeps working. Scratch and weight layout are free. **[Call]**
2. **A token's result must not depend on the batch.** The same token at the same position produces bit-identical state and logits at T=1 or inside any window, in any slot, whichever workgroup computes it. This, and only this, is what makes speculative output equal nospec output. It means one fixed accumulation order per product, used at every window size.
3. **No compiler reassociation.** AMD kernels are built without fast-math reordering, with FMA written explicitly. llama.cpp enabled global fast-math for HIP and reverted it ([S9] F16). **[Call]**
4. Activations stay Q8_1 and weights stay in integer form through the matrix products, as GGML defines them. The fast path is not bit-identical to the reference: integer dots are exact only inside a 32-element block, and the blocks are then summed in FP32 in orders the CUDA kernels chose for their own split-K shapes (`k_s8tc_packed_16r_sk8` and relatives). The fast path chooses its own order and is compared by tolerance (10.1).
5. Kernel arithmetic lives in plain inline functions that also compile as host C++, so CI can test it on x64 before any card is available. **[Call]**
6. **One harness, chosen after R1b.** Stage bodies are plain inline functions (rule 5), so they could be re-hosted later, but only one harness is built: the persistent kernel if R1b passes, standalone fused kernels if it does not. R1b runs on day one of home testing, before any stage is written. **[Call]**

### 6.3 NVIDIA-only surface and what replaces it

Counts verified in the tree on 2026-12-14.

| Surface | Count | Reference path | Fast path |
|---|---|---|---|
| Inline PTX `mma.sync` | 4 (`kernels_iq_sm86.cuh:131`, `:144`, `:780`; `kernels_iq_w4.cuh:2328`) | emulate the four helpers exactly (shuffle-gather or LDS) **[Builder]** | WMMA builtins or `sudot4`, own layout |
| `__dp4a` | 35 | `sudot4` family via compat | used directly |
| Warp shuffles | 172 | plain HIP shuffles via compat | native |
| `__ballot_sync`, `__any_sync` | 4 | compat; HIP returns 64-bit masks, truncate deliberately | native |
| `__syncwarp` | 8 | compat; check each site | native |
| `__byte_perm` | 9 | compat, exact bit function | native |
| `__vsub4`, `__vadd4`, `__vcmpne4`, `__vcmpeq4` | about 119 | compat, exact SWAR functions | native |
| `cuda_bf16.h`, `cuda_fp16.h` types and conversions | throughout | compat typedefs and exact conversions | native |
| cuBLAS | setup, 3 init warm-ups, 2 `cublasGemmEx` inside `matmul_iq` (`:868`, `:914`) | see below | own kernels; no BLAS on the fast path. **[Call]** |
| CUDA Graph | 64 lines; capture, instantiate, launch | direct launches by default; hipGraph only if R2 passes | not used |
| `cudaLaunchHostFunc` | 1 (PLE row-check debug) | compiled out | not used |
| Mapped host memory | `cudaHostAllocMapped` x6, `cudaHostRegister` x2 | section 9 | section 9 |

The compat functions for the SIMD-in-word and byte-permute intrinsics are exact integer functions and get host unit tests in Phase 0.

cuBLAS in the reference path: `matmul_iq` reaches `cublasGemmEx` for unpacked tensors above 8 tokens, in prefill and in verify windows of 16 to 128 alike; one site works in FP16 (`:868`), the other in BF16 with FP32 or BF16 output (`:914`). **[Call]** The AMD reference build calls rocBLAS or hipBLAS there, through the compat header, on FP32 copies if the library has no BF16 or FP16 GEMM; the builder confirms what the Windows SDK ships. A hand-written GEMM is the fallback only if the library is missing. This is simpler, faster, and keeps the reference's long Phase 1 runs (Gate B, long-context Gate A) to hours and its kernels under 250 ms. "No BLAS" is a fast-path rule only. cuBLAS's own rounding was never specified, so nothing exact is lost.

`--pf-chunk` accepts only 4096 and 8192 (`engine_iq.cu:4176`). The AMD build gets its own chunk setting that also allows smaller values, because the 250 ms limit may need them.

Other reference-path notes: `cpu_moe_iq.hpp` also holds helpers that Linux allocation code uses (`discover_physical_cpus`, `pin_current_thread_cpu`), so the CPU pool is disabled, not the header removed. The static cold-expert path through a device pointer array (`d_exp_ptrs`, `engine_iq.cu:1538-1572`) stays, because 512K may need it (section 9). The engine switches to hybrid CPU offload by itself whenever the experts do not fit (`want_hybrid`, `engine_iq.cu:1498`), which would pin all 10,240 experts (16 GiB) and launch kernels that wait for a CPU pool. **[Call]** The AMD build forces `want_hybrid` off at compile time, so only the static split can occur and only the cold share is pinned.

## 7. Performance budget

### 7.1 What a token costs

Weights touched per decoded token, from `model_format_iq.hpp` and `engine_iq.cu` (Derived). Small tensors are left out.

| Part | Weights per token |
|---|---|
| Routed experts: 8 of 256, each 3 x 512 x 2048, 40 layers | 1.007 B |
| Shared expert, 40 layers | 0.126 B |
| GDN, 30 layers (`qkvz` 12288 x 2048, `out` 2048 x 4096) | 1.007 B |
| QSA, 10 layers (q, k, v, o) | 0.275 B |
| Hyper-connections, 2 per layer (`down_inj` 260 x 8192, `up` 8192 x 256) | 0.338 B |
| Router | 0.021 B |
| lm_head, 248,320 x 2048 | 0.509 B |
| **Total decode** | **3.28 B** |
| Total prefill (no lm_head) | 2.77 B, so 5.5 GFLOP per token in matrix products alone |

Bytes per token at UD-IQ4_XS, context-independent part:

| Source | Experts | Dense | Total |
|---|---|---|---|
| Our load log (`benchmarks/a2a_rtx3090_ud_iq4xs/qwen4_serve.log`): 320 of 10,240 expert blobs from 16.25 GiB; packed dense 1.90 GiB plus raw 0.16 GiB | 0.55 GB | 2.21 GB | 2.76 GB |
| Strata's count from GGUF tensor offsets ([S9] section 2) | 0.55 GB | 2.03 GB | 2.57 GB |

The fast path chooses its own layout, so 2.6 GB is its figure. Plain-decode ceiling: about 370 tok/s at 960 GB/s, 330 at the 858 GB/s Caminus sustained on this card.

- **Dense weights are about 79% of a plain token's bytes**, at 6 to 7 bits per weight.
- **3-bit experts buy little on plain decode** (6% on the 3090, `README.md`); their value is in verify rounds and in 5 GiB of VRAM.
- **Plain decode cannot reach the target.** It is reached through speculation or not at all.

### 7.2 What a speculative round costs at short context

Proven on the RTX 3090, official 4-bit model: rounds of 8.4 to 8.6 ms (`benchmarks/a2a_rtx3090_ud_iq4xs/qwen4_gate_a_parity.log`). Tokens per round by workload, same directory, `qwen4_serve.log`: **chat prompts 2.20 to 2.97, about 2.5 on average**; code-like prompts up to 4.6; the parity board 2.67 to 3.77.

A round is three GPU steps: draft, verify, commit (D1). Bytes in an 8-token round (Derived, fast-path layout): dense 2.03 GB once, drafter and its compact head 0.29 GB, state traffic about 0.25 GB, experts 0.068 GB per distinct expert per layer. With U distinct experts per layer:

| U | Typical of | Round bytes | Floor at 960 GB/s | Floor at 858 GB/s |
|---|---|---|---|---|
| 8 | all tokens agree | 3.1 GB | 3.2 ms | 3.6 ms |
| 20 | a 4-token window (Proven for Qwen3-30B: 19 to 20 of 32, [S9] F2) | 3.9 GB | 4.1 ms | 4.6 ms |
| 40 | an 8-token window, estimated one third below independence | 5.3 GB | 5.5 ms | 6.2 ms |
| 57 | 8 tokens routed independently | 6.4 GB | 6.7 ms | 7.5 ms |

U for this model is not logged anywhere. It is measured first (R6).

Required round time:

| Target | At 2.5 tokens per round (chat) | At 3.0 | At 3.8 (code-like) |
|---|---|---|---|
| 420 tok/s | 6.0 ms | 7.1 ms | 9.0 ms |
| 525 tok/s | 4.8 ms | 5.7 ms | 7.2 ms |
| 630 tok/s | 4.0 ms | 4.8 ms | 6.0 ms |

Reading, plainly:

- **Chat at 420 needs a 6.0 ms round, which is the floor of an 8-token window.** No engine runs at its floor; the best published one on this card reaches 57% to 77% of it. So 2x on chat needs shorter windows, fewer bytes per round (D5, D6) or better acceptance. It is not reachable by removing overhead alone.
- **Coding at 420 needs 7 to 9 ms**, which is 1.2x to 1.6x the floor. Reachable if the persistent kernel does what Caminus's does.
- **3x on either is below the 8-token floor** and needs byte cuts and acceptance near 4 together.

### 7.3 Prefill at short context

5.5 GFLOP per token in matrix products (Derived); attention, the GDN recurrence, hyper-connection mixing and PLE are extra. 4,800 tok/s needs 26 TFLOPS delivered in products alone; 7,200 needs 40.

RDNA3 WMMA peak: 512 operations per clock per CU [S3] x 96 CUs x about 2.3 to 2.5 GHz gives 113 to 123 TFLOPS, the same for FP16 and IU8 (Derived; clock not verified). The targets need 23% to 35% of peak. The CUDA engine runs MoE prefill on INT8 tensor cores, which on NVIDIA outrun FP16; RDNA3 has no such advantage, so matching the 3090's 5,558 to 6,000 tok/s here needs higher utilisation than the CUDA engine achieves.

Evidence on this card ([S9]): Caminus 6,577 to 7,275 tok/s on Qwen3-30B-A3B, a lighter layer; hipfire 3,904 to 4,454 on this model family under Windows; Strata 2,000 to 2,700; llama.cpp 3,300 to 3,570.

- **4,800 is above every published prefill for this model family on this card.** Hypothesis, supported by Caminus's result on a lighter model.
- **7,200 equals the best published number for a lighter model.** Hypothesis; the stretch end.

### 7.4 Where the multiple has to come from at short context

| Step | Decode | Status |
|---|---|---|
| Persistent-kernel nospec at Caminus's fraction of the bound | 190 to 280 tok/s | Hypothesis; Proven for another model on this card |
| Speculation, 8-token rounds at 1.2x to 1.6x of the floor | chat 230 to 380, coding 350 to 550 | Hypothesis on AMD; the algorithm is Proven on NVIDIA; assumes DFlash2 accepts on Heretic-v3 as on the official model |
| Windows sized by the cost model (D4) | chat toward 420 | Hypothesis |
| Fewer bytes per round (D5, D6) and acceptance near 4 | 630 | Hypothesis |

### 7.5 Long context: 256K and 512K

This is where the owner's baseline sits: Strata held 223.9 tok/s while generating 48.8K tokens at 246K context.

**What grows with context (Derived from `engine_iq.cu:1802-1825`).** Only the 10 QSA layers. Each scores every group of 4 past tokens with the indexer, selects the top 512 groups, and attends over those 2,048 tokens.

| Per token, all 10 QSA layers | 64K | 256K | 512K |
|---|---|---|---|
| Indexer keys scanned (132 B per group of 4 tokens) | 22 MB | 87 MB | 173 MB |
| Indexer arithmetic (groups x 4 heads x 128) | 84 M MAC | 336 M MAC | 671 M MAC |
| Top-512 selections | 10, over 16K scores each | 10, over 65K | 10, over 131K |
| KV gathered for attention, 4-bit / 8-bit | 12 / 22 MB | same | same |

In an 8-token round the keys are read once and scored against 8 queries; the gather is at most 8 times the single-token figure. So a round at 256K adds about 0.18 GB and 2.7 G MAC, and at 512K about 0.27 GB and 5.4 G MAC: 0.2 to 0.3 ms of bandwidth and, at a quarter of the integer peak, 0.2 to 0.4 ms of arithmetic.

**What was measured (Proven, NVIDIA, `docs/BENCHMARKS.md`).** The cost is larger than the bytes suggest:

| Engine and card | Short context | 256K | 512K |
|---|---|---|---|
| Blackwell engine, RTX 5090, raw decode | 375 tok/s at 2K | 302 (-19%) | 283 (-25%) |
| Blackwell engine, RTX 5090, DFlash2 decode | 761 at 2K | 595 (-22%) | 561 (-26%) |
| Blackwell engine, RTX 5090, prefill | 18,702 at 2K | 13,577 (-27%) | 11,939 (-36%) |
| IQ engine, RTX 3090, 3-bit, an older build, DFlash2 decode | 169 at 64K | 168 at 240K | 135 at 512K |
| IQ engine, RTX 3090, 3-bit, an older build, prefill | 4,923 at 64K | 4,305 (-13%) | 4,430 (-10%) |

On the 5090 that is 0.6 to 0.9 ms per token at 256K to 512K, several times the byte cost on a card with twice this one's bandwidth. The likely reason is shape, not arithmetic: the selection runs as one workgroup per query (`k_qsa_topk_512grp_iq`, grid of B, block of 512), a narrow stage of the kind that cost Caminus more than a millisecond per token. Strata's own profile on this card shows QSA at 27% of its step even under 1K context ([S9] 1.2). There is no current-build long-context log for the IQ engine at 4-bit; the first on-card reference runs provide it.

**Budget assumption.** Per 8-token round on this card: +0.4 to +0.7 ms at 256K and +0.5 to +1.0 ms at 512K if the indexer is built wide (L1 below), +1.0 to +1.7 ms if it is not. In the 512K configuration with cold experts on the host add their misses (9.3): +0.2 to +0.8 ms.

**What that does to the target at 246K, in the 512K configuration.** Two cases, because the owner allows lighter weights that pass Gate B (9.5). Both assume an 8-token round with U near 40 and the wide indexer; neither has cold experts on the host.

| Weights of this engine | Round floor at 246K | Chat, 2.5 tokens per round, at 1.2x to 1.6x of the floor | Coding, 3.5 tokens per round, at 1.2x to 1.6x of the floor |
|---|---|---|---|
| Mixed track by layer (9.5): 0.2 to 0.35 GB fewer expert bytes per round | 5.7 to 7.0 ms | 225 to 365 tok/s, 1.0x to 1.6x of Strata's 224 | 315 to 510 tok/s, 1.4x to 2.3x |
| Mixed track plus dense at about 4.5 bits (D5): a further 0.7 GB fewer | 5.0 to 6.2 ms | 250 to 415 tok/s, 1.1x to 1.9x | 355 to 585 tok/s, 1.6x to 2.6x |
| All experts at 3-bit plus dense at 4.5 bits, if quality allows | 4.3 to 5.5 ms | 285 to 485 tok/s, 1.3x to 2.2x | 400 to 680 tok/s, 1.8x to 3.0x |

Plainly:

- The mixed track is first a VRAM lever. Its coldest experts are rarely read, so it shortens a round only a little; what it buys is every expert resident at 512K.
- **Dense at 4.5 bits is the lever that moves the multiple**: 2x on coding at 246K comes into range with it. 2x on chat needs the top of the range, which means the persistent kernel near 1.2x of its floor, window sizing (D4), and DFlash2 accepting on Heretic-v3 as on the official model.
- 3x at long context appears only in the last row and only for coding, at the top of its range. It is a stretch, and it depends on quality that has not been measured.
- Every row is Derived. All of them fall if R9 shows DFlash2 accepting less on Heretic-v3.

**Prefill at long context.** Rate is the whole-prompt average: prompt tokens divided by wall time from request to first token, cold. It falls with length because each prompt token scans all earlier groups (the average token of a 256K prompt adds about 6% arithmetic, of a 512K prompt 12%), and because chunk size shrinks at long context in the CUDA engine (2,048 to 1,024 above 262,144, `engine_iq.cu:996`). Proven losses: 10% to 13% on the 3090 IQ engine, 27% to 36% on the Blackwell engine. **[Call]** The prefill target is judged at three prompt lengths: 16K, 128K and 246K, each against Strata's same-session number at that length, and the absolute 4,800 to 7,200 is reported at each. A 246K prompt at 4,800 tok/s is 51 s; no single kernel in it may exceed 250 ms. With cold experts on the host, every prefill chunk also reads nearly all of them over PCIe; that cost is budgeted in 9.3.

## 8. Levers

"Measured by" names the experiment that settles each.

### Decode

**D1. One launch per step.** The precondition for everything else.

Evidence: about 850 launches per token in the CUDA step; 2.1 to 2.8 µs of GPU time per launch on gfx1100 on Linux and more on Windows; llama.cpp spends 4.4 of 12.2 ms per token outside kernels; Caminus's persistent kernel gives 257 vs 149 tok/s against llama.cpp on the same card ([S9] F1, F5).

A round has three steps because acceptance and exact sampling are host logic: **draft, verify, commit**. With staged PLE rows the host syncs after draft and after verify; commit is queued without a sync and the next draft follows it. So the claim is one persistent launch per step, three per round, not one per round. Moving greedy acceptance onto the GPU would fuse verify and commit; it changes control logic and is left as a later option, since three launches cost little and the gaps are what matter.

Candidates for a step: (a) hipGraph replay of translated kernels, ruled out as the fast path; (b) a few fused kernels per layer, 100 to 200 launches per step; (c) one persistent kernel per step.

**[Call]** (c) is primary. (b) is built instead of it, not beside it, if R1b fails (rule 6 of 6.2). The first review objected that a grid-wide spin barrier deadlocks under WDDM when a workgroup is not resident. That is right for a barrier that waits for all workgroups, so the design forbids one:

1. **Task tape, not a barrier.** Workgroups claim tasks from a shared tape and wait only on the stages a task depends on. Progress holds with one live workgroup; late starters join. Caminus is built this way (idea only).
2. **Grid sized from the card**, from queried device properties and measured occupancy.
3. **Bounded waits.** A workgroup that sees no tape progress within a fixed number of polls sets an abort flag; all exit. A stall ends in milliseconds.
4. **What an abort costs, stated plainly.** Draft and verify do not write committed state (verify writes speculative KV rows past the current position and its save buffers; the GDN state is not written in verify), so an aborted draft or verify is retried once. Commit, a nospec step and a prefill chunk update GDN state, conv state, PLE state and the QSA caches in place, layer by layer. An abort there, or a second abort of the same step, fails the request: the stream ends with an error, the sequence's state and its prefix-cache entries are dropped, and the next request prefills again. Tokens already streamed stay valid, because they were accepted before commit ran; nothing has to be retracted. Commit is queued without a sync (the host streams the round's tokens and advances its position right after queueing, `engine_iq.cu:3884-3915`), so a commit abort is seen at the next sync, after the following draft; that draft's output is discarded and nothing from it is streamed. No shadow state is budgeted; R1b must show aborts do not happen in practice.
5. **Cross-workgroup hand-offs.** Scratch addresses are reused from layer to layer and caches are not coherent across workgroup processors. A stage is published with a device-scope atomic release and consumed after an acquire, and the builder establishes, from AMD's documentation and the generated code, that loads of the published data cannot be served stale (cache-bypassing loads or distinct addresses per stage if needed). R1b checks hand-off correctness with checksums, not only progress.
6. **One step per launch, never one per request.** The host waits on an event. Never a registry change.

Register pressure: Caminus caps its kernel at 96 VGPRs to keep 16 waves per SIMD, and WMMA ops need about 240 ([S9] F1, F11). Decode and verify windows up to 8 use `sudot4` inside the persistent kernel; WMMA work (prefill, 16-wide bursts) may live in separate modules. **[Builder]**

Lesson from Caminus's trace: fewer, wider stages matter more than faster products. Each weight stage costs 3 to 5 µs beyond its bytes; one-task-wide stages cost a millisecond per token in total.

Measured by: R1, R1b, then step times for (c) and (b) against the floor.

**D2. Speculative decoding: DFlash2, lattice tree, suffix lookup.** Proven on NVIDIA with the official model.
1.8x to 2.4x over nospec on the 3090; up to 853 tok/s on edits. Host logic, reused unchanged. Its gain on Heretic-v3 is unknown.
Measured by: R9 first, then tokens per round and round time per category.

**D3. Union-aware verify.** Proven as an algorithm; the AMD cost is the open question.
Each distinct expert is read and decoded once per round and applied to the tokens routed to it. An active expert serves 1 to 4 tokens of a window, so routed experts use an integer dot product with a few columns sharing one decode (starting code: hipfire's multi-row verify GEMV, llama.cpp's few-row kernels, [S9] F2). Dense tensors and lm_head are shared by the whole window, but a window of 8 fills only 8 of a WMMA tile's 16 columns and a window of 4 only 4; whether WMMA or a multi-column dot is faster there is decided by R5. WMMA tiles are full only in 16-wide lookup bursts and in prefill.
Evidence: on NVIDIA an 8-token verify costs 1.35x to 1.5x one token (Proven, A6000). On this card Caminus measured 4 tokens at 2.2x one step ([S9] F2). Expect verify to be dearer here.
Measured by: U per layer per round (R6), verify time against window size.

**D4. Window sized by a cost model.** Hypothesis.
The verify length is chosen on the GPU by the draft selectors from the drafter's confidences (`k_df_selector_greedy_iq`, `k_df_selector_tree_iq`); linear-adaptive and tree modes are separate. The fast path's selector adds a cost term: expected accepted tokens per millisecond, with cost = dense bytes + expected union bytes for that length + fixed stage cost + the context term of 7.5. Only the expected U for a length is predictable, not the actual one. A 4-token window costs about 25% less than an 8-token one at the floor, so shorter windows win when the drafter is unsure. Any draft is verified exactly, so Gate A is unaffected.
Measured offline first: log confidences, accepted lengths and U on the suite with the reference path; fit; predict tok/s per policy before building.
16-node trees are dropped: the tree kernels, commit graphs and selector are built for 8 nodes in the reference.

**D5. Fewer dense bytes.** Hypothesis; the largest byte lever.
Dense is 2.0 GB of every round at 6 to 7 bits per weight. At about 4.5 bits it loses roughly 0.7 GB, 0.7 ms of floor.
**[Call]** This falls under the owner's "allowed if the measured loss is small" rule: Phase 4, when it meets 10.2. **[Owner]** It counts toward the multiple, with Strata on the owner's file (9.5). It needs a GGUF re-quantiser, which is not in this repo (llama.cpp's `llama-quantize` is MIT), and both engines must support the resulting tensor types.
Measured by: Gate B on the re-quantised file, then round time.

**D6. 3-bit experts, whole or by layer.** **[Owner]** allowed if the loss is small.
Cuts expert bytes 30%: 0.4 to 0.8 ms of an 8-token round's floor, and up to 5 GiB of VRAM, which at 512K removes the need for cold experts on the host. The mixed track of 9.5 is the first form and is mainly a VRAM lever: only rarely-read experts change, so by layer it saves 0.2 to 0.35 ms per round. All experts at 3-bit saves the full amount and is tried only if the mixed track leaves quality room.
Measured by: Gate B per 10.2, then the head-to-head.

**D7. Infinity Cache.** Not a lever. A round streams 3 to 6 GB through 96 MB.

**D8. Draft cost.** Hypothesis, small.
About 1.4 ms of a 12.6 ms round on the A6000 (Proven). One tape in the persistent kernel; the 98,304-id draft vocabulary is kept.

**D9. Host syncs per round.** Hypothesis.
Two syncs per round while PLE rows are gathered on the host: the drafted tokens must reach the host before verify (`engine_iq.cu:3761`, `:3795`). The embedding does not add one if it sits in mapped host memory (section 9). One sync per round needs the PLE table readable from the GPU (R3b).
Measured by: R1 gives the cost of a sync.

**D10. MTP drafting from the model's own `blk.40`.** Fallback and possible complement. **[Call]**
The engine has no MTP today; the packer strips `blk.40`. It is what the owner's Strata uses (`--spec 4`, IQ4_NL, 541 MiB). Published acceptance with MTP on this card is 66% to 90% per drafted token, and MTP roughly 1.5x to 2.5x over plain decode in other engines ([S9]); that is fewer tokens per round than DFlash2 gives on the official model, at a lower draft cost (one layer and a compact head per drafted token).
Size of the work, honestly: medium.

- Loader: keep `blk.40` when reading the GGUF (541 MiB of VRAM, which the 512K plan must then find).
- GPU: `blk.40` is about one full layer including its 256 experts; the fast path's layer stages are reused. The MTP-specific glue (how the last hidden state enters the layer, its norms and head) is taken from llama.cpp's `draft-mtp` or Strata, both MIT.
- Host: a draft loop that produces a linear chain of up to 8 tokens and feeds the existing linear verify windows. Verify, commit and acceptance are unchanged.
- Correctness: a wrong draft only lowers acceptance; Gate A cannot break. There is no MTP in the reference path, so the check is acceptance against Strata's on the same prompts.

Built only if R9 shows DFlash2 below the trigger in section 11, or later as a second drafter for positions where DFlash2 is unsure.

### Long context

**L1. Wide indexer.** Hypothesis; needed to keep the 2x at 256K.
Score all queries of a window in one pass over the keys, and select the top 512 while scoring, across all workgroups, instead of writing a score matrix and selecting with one workgroup per query. The reference's selection is not an exact top-512: it is a three-pass 256-bin histogram scaled by the global maximum, with ties in the threshold bin going to the lowest index (`kernels_iq_sm86.cuh:2070-2190`), and it cannot be reproduced in one pass. The fast path is not asked to match it. **[Call]** Its own rule is the exact top 512 groups by score, ties to the lowest group index: deterministic, and dependent only on that query's scores, so batch-invariant. It is compared with the reference by overlap of the selected sets and by the logit tolerance downstream (10.1), and covered by Gate B and the needle test. How many passes it takes is the builder's choice.
Measured by: R11, then round time against context.

**L2. Elastic KV.** Hypothesis; recovers short-context speed in the 512K configuration.
Strata grows the KV by taking over cold expert slots as the context fills, so nothing is cold until the context is long. It matters only in the fallback of 9.3, a static split that pays the cold-expert cost from the first token. Elastic growth needs segmented KV and expert eviction while running. Built only if the static split costs more than 3% on the short-context suites, and moot while the mixed track is in use. It stays deferred because it breaks the contiguous per-layer KV the reference uses; if it is ever built, snapshots keep the contiguous logical format and the segment table stays a private detail of the fast path, so rule 1 of 6.2 still holds.

**L3. KV precision.** 4-bit KV is the default above 64K, matching Strata's `q4_0` (both 4.5 bits per value in blocks of 32). It is a quality-relevant choice: the needle test and Gate B are run at that setting.

### Prefill

**P1. Grouped MoE GEMM.** Hypothesis for rate. Tokens sorted by expert, each expert tile read once per chunk, gate and up fused with SwiGLU ([S9] F7).

**P2. Dense GEMM on WMMA, FP16 or IU8.** Hypothesis for rate. Same peak; choose by measurement. **[Builder]**

**P3. Chunk-64 WY for GDN.** Proven on NVIDIA (comment at `engine_iq.cu:2499`). The only implementation in this repo is the CUDA one (`k_pf_gdn_wy_*`); the Metal engine has the sequential recurrence only. Outside prior art: llama.cpp's chunked GDN (MIT) and hipfire's chunk kernels (Apache-2.0) ([S9] F8).

**P4. Utilisation above the CUDA engine's.** Hypothesis; needed for both ends of the prefill target. No dequantise pass, low launch count per chunk, chunk size under the 250 ms limit, hand kernels instead of BLAS. If R5 shows WMMA well under its stated rate with streamed weights, the prefill target is restated from the measurement and reported.

**P5. Batched indexer in prefill.** With L1, the keys are read once per chunk and the selection is done in the scoring pass; chunk size need not shrink at long context.

### Not pursued

Exact lm_head shortlists; early exit inside a verify pass; activations below 8 bits; IU4 WMMA (non-linear codes); wave64; 16-node trees; approximate indexer search; CPU execution of experts; Vulkan (plan B only if HIP on Windows proves unworkable).

## 9. Memory plan

**[Call, 2026-12-15; owner may override]** KV precision is chosen per run from the requested context, never fixed by the build. Default profile: 512K context with INT8 KV (about 5.5 GiB with indexer keys; better long-range quality than the owner's current Strata q4_0 at the same speed, since attention reads only the selected 2,048 keys per layer, about 24 MB per step at INT8 against 2.6 GB of weights). Opt-in profile: 1M with INT4 KV (about 5.95 GiB), which is the 4090 floor's setting and is measured for the floor. Contexts that fit at INT8 use INT8; only longer ones drop to INT4. The head-to-head against Strata at long context also runs INT4, to match its q4_0.

### 9.1 Sizes from the code

Per token of context, all 10 QSA layers (`engine_iq.cu:1802-1822`):

| KV format | K + V + scales | Bytes per token |
|---|---|---|
| BF16 (`kv_mode` 0) | 2 x 512 x 2 B x 2 | 20,480 |
| INT8 (`kv_mode` 1) | 2 x 512 B + 64 B scales | 10,880 |
| INT4, blocks of 32 (`kv_mode` 2) | 2 x 256 B + 64 B scales | 5,760 |
| Indexer keys (one 128-byte key and a scale per 4 tokens) | | 330 |

| Context | INT8 KV + indexer | INT4 KV + indexer |
|---|---|---|
| 64K | 0.68 GiB | 0.37 GiB |
| 256K | 2.74 GiB | 1.49 GiB |
| 512K | 5.47 GiB | 2.97 GiB |

Fixed: GDN state 60 MiB (30 layers x 32 x 128 x 128 FP32); drafter context 10 MiB (5 layers x 2,048-token window); GDN conv state 2.8 MiB; PLE conv state 0.14 MiB. Scratch that grows with settings: the indexer score buffer (16 queries x groups x 4 B at long context, 8 MiB at 512K) and the per-window save buffers, which is why the CUDA engine halves its largest verify window and prefill chunk above 262,144 tokens (`engine_iq.cu:991-996`).

### 9.2 VRAM by context band

Baseline (Proven): the 3090 used 21,637 MiB (21.13 GiB) with this track at 64K INT8, with the embedding and drafter codebooks in host memory (`README.md` line 103). Without its KV that is 20.45 GiB.

What the card offers: 24 GB less the display (0.5 to 1.5 GiB when the monitor is on the XTX) less the reserve. **[Call]** Reserve 1,024 MiB, the same as the owner's Strata setting. That leaves about 21.5 to 22.5 GiB; R0 and R4 measure it.

| Band | KV | Need (4-bit experts all resident) | Fits? | Default **[Call]** | Speed cost |
|---|---|---|---|---|---|
| up to 64K | INT8 | 21.1 GiB | yes, narrowly | all experts in VRAM | none |
| up to 256K | INT4 | 21.9 GiB | only with a small display share | all experts in VRAM with the owner's file if R4 allows, else the mixed track of 9.5 with a small share | none |
| up to 512K | INT4 | 23.4 GiB with the owner's file (about 22.9 with the smaller windows and chunks the CUDA engine uses there); 21.5 to 22.3 GiB with the mixed track of 9.5 | only with the mixed track | the mixed track, every expert in VRAM | none in speed; quality per Gate B |
| 256K with INT8 | INT8 | 23.2 GiB | no | not offered by default | |

`blk.40` for MTP (D10) would add 0.53 GiB to every row.

**Engine defaults the AMD build sets explicitly [Call].** Left alone, the engine picks BF16 KV up to 64K and INT8 up to 512K (`engine_iq.cu:1458-1461`; INT8 at 512K is 5.47 GiB), reserves 768 MiB on Windows (`:4096`), and defaults to `--ple-io ram`, which pins the whole PLE table on Windows because its memory guard is Linux-only. The AMD build's defaults are: INT8 KV up to 64K and INT4 above, reserve 1,024 MiB, staged PLE rows; `--ple-io ram` is refused unless R3b has passed.

**The judged configuration is the 512K band [Call]**, because that is how the owner runs Strata: one configuration for every prompt length. With the mixed track every expert is resident at every context length, so nothing is paid for it at short context.

### 9.3 Fallback: cold experts on the host

Used only if the mixed track of 9.5 fails Gate B or does not fit. Not built otherwise.

The CUDA engine already supports experts behind a device pointer array that points either into VRAM or into mapped host memory, with placement by a measured routing profile (`--expert-profile`, `--dump-expert-profile`, `engine_iq.cu:1511-1572`). No CPU computes anything; the GPU reads the cold expert over PCIe. That is the mechanism used here, on both paths.

- Evidence for hit rates (Proven, official model): with the repo's profile the hottest 75% of experts cover 98.76% of routing hits (`docs/BENCHMARKS.md:16`). Strata reports 99.9% GPU hits at 255K with its calibrated profile.
- Decode: a round of 8 tokens makes 2,560 routing selections (8 tokens x 8 experts x 40 layers), and hit rates are counted per selection. At 99.9% that is 2.6 cold selections, at 99.7% 7.7. A cold read is 1.7 MB over PCIe instead of from VRAM: 70 to 100 µs if the link gives 20 to 25 GB/s (not measured on this PC). So +0.2 to +0.8 ms per round, a little less when two tokens of a round share a cold expert.
- Prefill: a chunk of 1,024 to 2,048 tokens routes to nearly every expert of every layer, so each chunk reads the whole cold share, 1 to 2 GiB, over PCIe: 40 to 100 ms per chunk. At 4,800 tok/s a 2,048-token chunk has 427 ms, so prefill is 10% to 25% slower in this configuration, and worse with smaller chunks. Larger chunks dilute it (the owner's Strata uses `--prefill 4096`); nothing removes it except having every expert resident (9.5).
- The profile must be Heretic-v3's own: the reference path writes one on the owner's kind of prompts (R10). Whether Strata's calibrated 40x256 profile can be converted is for the builder to check.
- Options weighed for making room at 512K:

| Option | Frees | Weights unchanged | Depends on | Verdict |
|---|---|---|---|---|
| INT4 KV | 2.5 GiB vs INT8 | yes (KV precision changes; same as Strata's) | nothing new | default above 64K |
| Cold experts in page-locked host memory | 1 to 2 GiB | yes | R3a | fallback at 512K |
| Mixed track: 3-bit for the coldest layers or experts (9.5) | up to 4.5 GiB | no | Gate B | default at 512K |
| Elastic KV (L2) | nothing; moves the cost to long contexts only | yes | segmented KV | later |

If the mixed track fails Gate B and R3a fails too, 512K is not available and the cap is 256K; the owner is told.

### 9.4 Host memory

| Item | Where **[Call]** | Size |
|---|---|---|
| Cold experts (fallback of 9.3 only) | page-locked, GPU-mapped (`hipHostMalloc` mapped) | none by default; 1 to 2 GiB in the fallback |
| Embedding | page-locked, GPU-mapped, as the CUDA engine does on 24 GB (`engine_iq.cu:987`). The draft reads it too (anchor and mask rows) | 0.95 GiB |
| Drafter codebooks | page-locked, GPU-mapped, as today (`:1265`) | 0.24 GiB |
| PLE table | unpinned file mapping; rows gathered on the host and copied to a VRAM buffer each step. The CUDA engine's `--ple-io direct` on Windows still hands the GPU a mapped staging buffer (`:1369`); on AMD that buffer becomes a plain copy | 10.73 GiB of file cache, not pinned |
| Prefix-cache blobs | pinned, not mapped | as configured |

Page-locked total: about 1.5 GiB by default and 3.5 GiB in the fallback, including the 292 MiB that `tools/serve.py`'s default four prefix-cache slots pin; well inside 32 GB. Mapped host memory holds the embedding and codebooks, as in the CUDA engine. If R3a fails, the embedding and codebooks fall back to staged copies and VRAM respectively (0.24 GiB more).

**PLE zero-copy (R3b) [Call].** Pinning 10.73 GiB next to 3.2 GiB already locked leaves little. Adopted only if all hold: registration of the read-only mapping works and rows read correctly; at least 8 GiB of RAM stays free and the pagefile does not grow in a 30-minute run; it removes the second sync and that is worth at least 3% decode on chat and code; Strata's numbers in the same session are unaffected.

The owner may drive the monitor from the 9800X3D's integrated graphics, which frees the display's VRAM share; the design must not require it, and R1b runs with the display on the XTX.

### 9.5 Lighter weights

**[Owner]** This engine may run lighter weights than Strata, and they count toward the 2x to 3x, provided Gate B passes under the owner's bar (10.2). Strata keeps the owner's 4-bit file. The candidates are a mixed expert track (3-bit for the coldest experts) and dense tensors at about 4.5 bits (D5). The track is named in every claim.

**The mixed track.** The coldest experts at 3-bit (IQ3_XXS, 98 bytes per 256 weights against 136 for IQ4_XS), the rest untouched. Each 10% of expert bytes moved to 3-bit frees about 0.45 GiB.

VRAM at 512K, 4-bit KV, every expert resident (Derived from 9.2):

| Share of experts at 3-bit | VRAM needed | Fits 21.5 to 22.5 GiB? |
|---|---|---|
| 0% (the owner's file) | 23.4 GiB | no |
| 25% | 22.3 GiB | with a small display share |
| 42% | 21.5 GiB | yes |
| 100% | 18.9 GiB | yes, 2.6 GiB to spare |

So the mixed track needs **21.5 to 22.3 GiB at 512K with the coldest 25% to 42% of experts at 3-bit**. Each figure is about 0.5 GiB lower with the smaller windows and chunks the CUDA engine uses above 262,144 tokens. MTP (D10) adds 0.53 GiB, about 12 points of share. Dense at 4.5 bits saves a further 0.7 GiB, about 15 points.

**[Call] It is the default for the 512K configuration** when two things hold: with a 3-bit share of at most 50% every expert is resident with the 1,024 MiB reserve intact (R4, R10), and the track passes Gate B. Otherwise the fallback of 9.3 applies.

Why the coldest experts: with the repo's routing profile for the official model, the coldest 25% of experts receive 1.24% of routing selections (`docs/BENCHMARKS.md:16`). Heretic-v3's own profile is measured in R10.

What it removes: cold experts on the host, and with them the decode miss cost, the prefill PCIe cost, mapped host memory as a condition for 512K, and any reliance on the engine's placement switch.

What it does not do: shorten a round much (7.5). The byte lever is D5.

What it needs:

1. A 3-bit quantiser for experts. None is in this repo; llama.cpp's is MIT. Quantising from the full-precision Heretic-v3 weights is better than re-quantising the 4-bit file; the owner would need to have or fetch them. A host tool, built in Phase 0.
2. A choice of granularity. By layer: whole layers' experts at 3-bit. The reference path already handles a different type per layer, so the on-card oracle stays intact; 25% to 42% is 10 to 17 of the 40 layers, chosen by routing share and measured sensitivity. By expert: targets the truly cold experts and should cost less quality, but the reference dispatches one type per layer, so it needs a reference change and a per-expert type table in the file. **[Call]** By layer first; by expert only if by layer fails Gate B.
3. Gate B per 10.2 against the owner's file on this engine, on the reference path first, plus the needle test.
4. Reporting per 10.4: the track is named, and a same-file result stands beside it.

## 10. Correctness and measurement

### 10.1 Gate A and the fast-versus-reference comparison

**Gate A holds within each path.** Reference-nospec against reference-hybrid; fast-nospec against fast-hybrid and fast-dflash2. Zero mismatches on the same board as `benchmarks/a2a_rtx3090_ud_iq4xs/qwen4_gate_a_parity.log` (short, 10K and 20K prompts, 128 tokens), plus prompts at 128K, 246K and 500K. On the fast path this follows from rule 2 of 6.2 and is tested directly: the same token run at window sizes 1, 2, 4, 8 and 16, in every slot, must give identical bits.

Sampling: when a sampling path changes, the existing rule applies (greedy parity and rejection-sampling equivalence). The sampling head is behind the seam.

**Determinism.** Each path, run twice, gives identical tokens and state hashes; the fast path also with different workgroup counts.

**Fast against reference is a tolerance, not bit-identity [Call].** By snapshot replay (6.2), over at least 2,000 steps spread across the board, including long-context snapshots:

- maximum absolute difference over the top-64 logits: at most 0.05 on every step, at most 0.01 on the median step;
- same argmax on every step where the reference's margin between its first and second logit exceeds 0.1;
- state after the step: maximum relative difference recorded per buffer; no fixed bound until the first measurements exist;
- QSA group selection: overlap between the two paths' selected groups recorded per step and layer; at least 99% on the median step is expected, since the rules differ only near the threshold (L1). A replay option feeds the reference's selection to the fast path, to separate selection differences from arithmetic ones.

The numbers are proposals from expected FP32 rounding and are tightened or corrected after the first on-card comparison. A step outside them is a bug until shown otherwise. Gate B is run on the fast path itself (10.2).

**Reference against outside engines, sanity only.** The AMD reference's greedy tokens against stock llama.cpp HIP on the same GGUF on the home PC. Early divergence on every prompt means a translation bug. **[Call]** (The 3090's saved ids are for the official model and do not apply to Heretic-v3.)

### 10.2 Gate B

**[Call]** The BF16 reference logits (`.q4lg`) are assumed unavailable, for the official model and certainly for Heretic-v3.

There is no existing score for Heretic-v3. The on-card reference path sets the baseline: HumanEval-164 and GSM8K-200 through `tools/eval_accuracy.py`, at INT8 KV and at INT4 KV. For orientation only, the official 4-bit track scores 151/164 on HumanEval on the 3090 (`benchmarks/a2a_rtx3090_ud_iq4xs/gate_b_ud_iq4xs_humaneval164.json`; the README matrix row at line 147 still shows an older 95.1% and is not used). An abliterated model may sit elsewhere.

The fast path must score within 2 problems of the reference on each suite, and INT4 KV within 2 problems of INT8.

Long context: the 50%-depth needle test at 256K and 512K, as in `docs/BENCHMARKS.md`, on both paths.

**[Owner] Threshold for "small loss"** on a 3-bit, mixed or re-quantised file, against the owner's 4-bit GGUF measured on the same card and engine:

- HumanEval-164 plus GSM8K-200: at most 4 fewer solved of 364.
- No category in the suites produces visibly broken output.
- A logit-agreement clause. The owner accepted it as "chat KLD against BF16 at most 1.5x the 4-bit track's and top-1 at most 1.5 points lower". Without BF16 logits that cannot be computed, so **[Call]** it is measured as agreement with the 4-bit build: `--dump-logits` on both files over the chat positions of `benchmarks/quality/kld_v2.ids`, then `tools/eval_kld.py compare` with the 4-bit dump as reference. Pass: top-1 agreement at least 96% and KLD at most 0.03. These two numbers are a proposal awaiting the owner's confirmation; no lighter track is called approved on this clause until they are confirmed. The builder checks that `compare` accepts a chat-only subset; if not, it is run over the whole set and the chat rows are read.

### 10.3 Spills

For every hot kernel the compiled gfx1100 code object shows a private (scratch) segment size of 0, and VGPR count and occupancy are recorded. Checked in CI. **[Call]** Spills were Strata's largest single loss on this card ([S9] F9).

### 10.4 Head-to-head against the owner's Strata

**[Owner] The baseline, to be reproduced exactly:**

| Item | Setting |
|---|---|
| Engine | Strata 0.1.76, RDNA3 HIP build, Windows |
| Model | `Qwen4-35B-A3B-Uncensored-Heretic-v3`, UD-IQ4_XS GGUF: 20.5 GB trunk plus the 11.5 GB Q4 PLE table |
| Drafter | the model's own MTP layer `blk.40`, IQ4_NL, 541 MiB of VRAM; `--spec 4`; `STRATA_SPEC_COST=1` |
| Context | 512K; `--kv q4_0 --kv-grow` (KV grows by borrowing cold expert slots; 99.9% GPU expert hits at 255K) |
| Tuning | calibrated 40x256 expert routing profile; `--prefill 4096`; hipBLASLt table on; `--vram-reserve-mib 1024`; `STRATA_ARENA_RAM_WAIT_S=0`; 2 GB page-locked expert complement |
| Vision | mmproj-BF16 on the CPU, 8 threads (loaded as the owner has it; no image prompts in the suites) |
| Measured by the owner | decode 171 to 224 tok/s (223.9 while generating 48.8K tokens at 246K context); prefill 2,000 to 2,430 tok/s; cold load about 18 s |
| Hardware | 9800X3D, 32 GB RAM, RX 7900 XTX |

**Rules.**

1. Strata runs with exactly these flags and environment variables, from the owner's own launch script, which is saved with the logs. The speculative drafter is whatever this configuration gives; no second Strata configuration is tried.
2. **[Owner]** Strata always runs the owner's Heretic-v3 GGUF and PLE GGUF. This engine runs either the same trunk file or a track derived from it that has passed Gate B under 10.2; the PLE file is always the same. Every claim names the track ("same file", "mixed 3-bit, N layers", "mixed plus 4.5-bit dense"). SHA-256 of every file is recorded. **[Call]** A same-file result is always reported beside a lighter-track result, in the largest configuration the owner's file fits with every expert resident (256K).
3. qwen4_fast_amd runs in its 512K configuration for every judged run (9.2), 4-bit KV, on the approved track.
4. Same boot, same driver, nothing else on the GPU. One warmup, then three measured passes each, engines alternated. Median and spread; VRAM and RAM for both; cold load time for both.
5. The multiple is computed against Strata's same-session number for the same run. The absolute aim (420 and 4,800 at the low end) is reported beside it and stands even if Strata comes in under the owner's 171 to 224. If Strata comes in under 171 the session is first checked against the owner's setup before anything is claimed.
6. Logs go to `benchmarks/a2a_rx7900xtx_heretic_v3/` in the same file set as the 3090 directory, plus the Gate A log and driver and SDK versions.

**Runs.**

| Run | Source | What it gives |
|---|---|---|
| 16-prompt suite, greedy and sampled | `tools/bench_a2a_strata.py` with `--cold-nonce` | short and 8K to 18K decode and prefill per category |
| standard-v1 | `tools/bench_standard_v1_a2a.py`, if its corpus is available | cross-check, reported |
| Long prompts at 128K and 246K | the suite's deterministic codebase builder, extended to those lengths (tool change, 10.6): one code-fix question and one explain-in-prose question at each length, 1,024 new tokens | prefill and decode at long context |
| Long generation at 246K | one of the 246K prompts with 48,000 new tokens, greedy | the owner's own measurement, matched |
| 512K works | fill to about 500K, generate 1,024 tokens, Gate A and needle | functional; rates reported, not judged |

**Judged figures [Owner: coding and chat; the mapping is a Call].**

| Figure | Categories | Rule |
|---|---|---|
| Chat decode | `prose`; the prose question at 128K and 246K | tok/s, each context band quoted separately |
| Coding decode | `code`, `long_8k`, `long_16k`; the code question at 128K and 246K; the long generation | tok/s, each band separately; `code` alone quoted beside the short band |
| Prefill | `long_16k`, 128K, 246K | whole-prompt tok/s at each length |
| Reported, not judged | `edit` (suffix bursts make it the fastest category by far), `json`, sampled runs, standard-v1, 512K | always shown |

A decode multiple is claimed only when chat and coding each reach it, greedy, in the short band and at 246K, and `code` alone reaches it in the short band. Decode and prefill are never blended, and neither are context bands.

### 10.5 Before the card is available

- CI compiles the AMD binary and the selftest for gfx1100 on every push to the branch.
- The existing `ci.yml` runs only for `main` and has no nvcc, so it does not protect the NVIDIA build on a branch. The new workflow therefore also compiles `engine_iq.cu` with nvcc in the same CUDA container `build-release.yml` uses. **[Call]**
- Host tests on x64 for kernel arithmetic and for the compat integer intrinsics, against the existing CPU reference code and golden vectors.
- Host-side load of the owner's GGUF (section 5), if the owner provides the file's tensor listing or runs the check script.
- The spill check of 10.3.

**[Call]** CI runs in GitHub Actions on a branch of the fork, in a new workflow file so `build-release.yml` is untouched: a Linux ROCm container for a fast gfx1100 compile check, the nvcc job above, and Windows to produce the executable. For Windows, use ROCm's own clang with VS 2022 on a `windows-2022` runner (newer MSVC breaks HIP builds), from the HIP SDK or the TheRock gfx110X tarball; ship `amdhip64_7.dll` and `amd_comgr.dll` beside the executable as Strata does ([S9] F16). If no unattended install works on a hosted runner, the owner builds at home.

### 10.6 Tool changes AMD needs

- `tools/serve.py`: runs without `nvidia-smi`, but has no VRAM telemetry for AMD; and it adds flags by itself (for example `--allow-sampling` and prefix-cache slots). The builder checks what those do to a greedy request and to pinned RAM on a 32 GB machine.
- `tools/bench_a2a_strata.py:342` and `tools/bench_standard_v1_a2a.py:127`: VRAM is read from `nvidia-smi`; add a probe that works on AMD.
- `tools/bench_a2a_strata.py`: the deterministic codebase builder extended to 128K and 246K prompts, and a long-generation mode.
- `tools/eval_accuracy.py`: hard-codes Linux `/root/...` paths and `--mode dflash2`; add path and mode arguments.
- `tools/bench_a2a_strata.py:373`: a 300 s request timeout. The 246K runs need more (Strata's own prefill of 246K tokens takes about 100 to 120 s, and 48,000 tokens at 200 tok/s take 240 s); make it an argument.
- `tools/serve.py:3865`: `thinking_loop_guard` is on by default and can cut a long greedy generation; it is switched off for the long-generation run and that is recorded.
- Nothing is needed for weight reads: `gguf_trunk.hpp` reads with single-threaded `fread`, and the load-time repack buffer on the GPU is freed before the engine measures free VRAM.

## 11. Risk checks to run first on the home PC

One script, one log. R0 to R5 and R11 need no model. Order is by how much each can change the plan.

| # | Check | Passes when | If it fails |
|---|---|---|---|
| R0 | Record driver, HIP runtime version, CPU, RAM, free and total VRAM at idle, which adapter drives the display | log exists | nothing runs without it |
| R1 | Launch cost: 1,000 trivial kernels launched directly; one launch plus event wait; a 20 MB staged copy | numbers recorded | no failure; sets the cost of (b) and of each sync |
| R1b | Persistent kernel on a synthetic task tape (no model) at decode-like stage counts with reused scratch addresses and a checksum per stage; grid sized from the queried capacity; display on the XTX; 30 minutes with desktop activity and video playing | zero aborts, zero device resets, zero checksum errors, no step over 50 ms, identical results at different workgroup counts | D1(b) is built instead; targets restated from R1 |
| R3a | `hipHostMalloc` mapped, 1.5 GiB page-locked; GPU reads it through the device pointer; GB/s for 1.7 MB reads at random offsets | correct data; rate recorded | embedding by staged copy, codebooks in VRAM; the cold-expert fallback of 9.3 is unavailable |
| R9 | **DFlash2 acceptance on Heretic-v3.** Reference path, hybrid mode, the suite's chat and code prompts plus one 128K prompt; tokens per round per category. Speed does not matter for this | chat at least 2.2 and code at least 3.0 tokens per round (the official model on the 3090 gives 2.5 and 3 to 4.6) | below those: D10 (MTP) moves into Phase 2; below 1.8 on chat: MTP becomes the primary drafter and the budget of 7.2 is redone with its acceptance |
| R10 | **VRAM at 512K.** Reference path in the 256K configuration with the owner's file: write Heretic-v3's routing profile on the suite. From it and R4's free VRAM, fix the 3-bit share the mixed track needs. Then load the mixed track at 512K, INT4 KV; bandwidth at full load compared with 80% load | every expert resident; 1,024 MiB free; no bandwidth drop near full | a larger 3-bit share (with Gate B), or the fallback of 9.3 |
| R11 | **Indexer scan rate.** Synthetic keys for 65,536 and 131,072 groups x 10 layers; score 8 queries in one pass with `sudot4` and select the top 512 by the fast path's rule (L1); compare with a plain scalar implementation of the same rule | identical selections; at most 0.5 ms per round at 256K and 0.8 ms at 512K | the long-context rows of 7.5 are restated from the measured time |
| R5 | Bandwidth and arithmetic: streaming sum over 8 GiB; `sudot4` GEMV on 4-bit data with 1, 2, 4 and 8 columns; WMMA FP16 and IU8 with 4, 8 and 16 live columns, on in-register operands and on streamed weights; GPU clock during bursts with 0.1 ms gaps | GB/s and TFLOPS recorded; integer results equal a scalar result bit for bit | if IU8 is wrong or slow, FP16 for prefill; restate the prefill target |
| R4 | Allocate the planned VRAM for each band; R5's bandwidth test on the last slab | same bandwidth at 80% and at full plan; reserve intact | the retreats of 9.2 |
| R6 | Reference path loads the owner's GGUF and generates; determinism; U per layer per round and draft confidences logged; long-context decode and prefill of the reference at 64K, 128K, 246K as a shape check | identical tokens twice; U recorded | a load or determinism failure blocks everything |
| R2 | hipGraph capture and replay with two streams and events | replay equals direct output | nothing: direct launches are the default |
| R3b | `hipHostRegister` on the read-only PLE mapping | the conditions of 9.4 | staged rows stay |
| R7 | Longest single kernel in reference prefill at 246K and in the selftest | under 250 ms | smaller chunks through the AMD build's own chunk setting (6.3); never a registry change |
| R8 | Strata with the owner's exact configuration, runs of 10.4; stock llama.cpp HIP for the sanity check of 10.1 | its numbers within the owner's 171 to 224 and 2,000 to 2,430 | the session is checked against the owner's setup before any comparison |

R1, R5, R6, R9, R10 and R11 refill the models of 7.2 and 7.5. Phase 3 does not start until that is done and the refilled budget, with what it says about 2x at 246K, is sent to the owner.

## 12. Phases **[Call]**

| Phase | Content | Exit |
|---|---|---|
| 0 | Compat header; reference path compiling for gfx1100 in CI with rocBLAS in place of cuBLAS, its own chunk setting, and the explicit defaults and placement switch of section 9; snapshot and trace format; selftest with the synthetic task tape and indexer test; host tests; tool changes of 10.6; the quantiser tool of 9.5; host-side checks of the owner's trunk GGUF and of the PLE GGUF's type. Compile-only. | green CI including nvcc; NVIDIA build unchanged |
| 1 | Home PC: risk checks; the reference path passes Gate A and Gate B on Heretic-v3, at 64K and at long context. The mixed track is produced from R10's profile and put through Gate B on the reference path. Slow is expected. | logs for all checks, Gate A, Gate B, the refilled budget |
| 2 | Fast path stage by stage on the harness R1b selected, compared by snapshot replay; then speculation; then the 512K configuration on the mixed track. MTP (D10) here if R9 says so. | fast path passes 10.1 and 10.2; head-to-head run 1 |
| 3 | Tuning against the floor: wide indexer (L1), window policy (D4), prefill kernels, elastic KV (L2) if the static split costs over 3%. | best same-weights result on every judged figure |
| 4 | Further lighter-weight levers, each with its own Gate B: D5 (dense at about 4.5 bits), then a larger 3-bit share. | best measured result toward 2x to 3x at 246K |

The owner runs a script on the home PC and sends the logs back. Every run is one command and writes one directory.

**[Owner]** Fable does planning and design; Gemini does all reviews.

## 13. Decided and open

**Owner's decisions.** Hardware and home PC (9800X3D, 32 GB); native Windows HIP SDK, not WSL; installs the SDK and VS Build Tools at home if CI cannot build; compile-only until home testing; target +100% to +200% over the owner's exact Strata setup, with 420 to 630 and 4,800 to 7,200 as the absolute aim; the multiple holds at 256K and beyond and 512K works; the model is Heretic-v3, and Strata keeps the owner's GGUF; this engine may run lighter weights (mixed 3-bit track, dense at about 4.5 bits) that count toward the multiple when Gate B passes, the track named in every claim; workload is coding and chat; vision is out for now; 3-bit allowed if loss is small, with the threshold of 10.2; no speed traded for portability, compat header for plumbing only and native kernels for everything hot; reuse the host side and write the AMD GPU side fresh; Fable plans, Gemini reviews.

**Assistant's calls.**

- Base stays a qwen4_fast port; kernels may be lifted from hipfire and llama.cpp with their notices; nothing from AGPL sources.
- NVIDIA build keeps compiling, checked by an nvcc job in the new workflow; phase order.
- One weight layout per process; reference and fast compared by step traces and snapshot replay; the seam list.
- Gate A within each path by batch invariance; fast against reference by tolerance, with the proposed bounds.
- Kernel rules: batch-independent results, no reassociation, integer arithmetic kept, host-compilable arithmetic, one harness chosen after R1b.
- D1(c) persistent kernel as primary, as a task tape with bounded waits; three launches per round; one retry for an aborted draft or verify; an abort in commit, nospec or prefill fails the request and forces a new prefill, with streamed tokens left standing; gated by R1b.
- rocBLAS or hipBLAS in the reference build only; no BLAS on the fast path; the AMD build's own chunk setting; `want_hybrid` forced off; KV, reserve and PLE I/O defaults set explicitly; no hipGraph on the fast path; shuffles map to the plain forms; CPU expert execution out.
- Routed-expert verify on integer dot products; WMMA or multi-column dot for shared products by measurement; window sizing by cost model in the selector; 16-node trees dropped.
- Direct GGUF load of the owner's file; Q4_0 PLE decoding added if the owner's table needs it; DFlash2 acceptance measured first (R9) with stated triggers; MTP from `blk.40` as fallback, sized medium.
- Memory: INT8 KV to 64K and INT4 above; 1,024 MiB reserve; the mixed track as the 512K default when every expert then fits, by layer first; cold experts on the host only as the fallback; embedding and codebooks in mapped host memory; staged PLE rows; the R3b rule; the judged configuration is the 512K band; elastic KV only if the static split costs over 3%.
- Long context: the wide indexer as a required lever for 2x at 256K, with the fast path's own exact top-512 rule compared by overlap; prefill judged at 16K, 128K and 246K as whole-prompt averages.
- 250 ms kernel limit and no registry changes.
- A same-file result is always reported beside a lighter-track result, at the 256K configuration.
- BF16 reference logits assumed unavailable; the agreement-with-4-bit clause and its two numbers.
- Head-to-head: the owner's launch script unchanged for Strata, the run list, the category mapping with `edit` reported only, and the rule that chat and coding must each reach a claimed multiple in the short band and at 246K.
- Offline comparison only: snapshot replay with optional per-layer outputs; no in-process dual-layout mode.

**Awaiting the owner's confirmation.** The two agreement numbers of 10.2 (top-1 at least 96%, KLD at most 0.03).

**Left to the builder.** File and function structure under `csrc/amd/`; how the four `mma` helpers are emulated; tape and stage layout, modules per tape, workgroup sizes and occupancy; how cross-workgroup hand-offs are made safe; tile and weight layouts; FP16 or IU8 per prefill product; which outside kernels to lift; snapshot and trace file format; scratch layout; the selftest's form; CI details; the compiler flags that satisfy rule 3.

**Open, settled by measurement.** DFlash2 acceptance on Heretic-v3; U for this model; launch and sync cost on Windows; whether the persistent kernel survives R1b; whether mapped host memory works and at what rate; Heretic-v3's routing profile and the quality of the mixed track; indexer time at 256K and 512K; WMMA rate with streamed weights; how much display share the card loses.

## Sources

- [S1] AMD HIP SDK for Windows, system requirements 7.1.1 and release notes: https://rocm.docs.amd.com/projects/install-on-windows/en/docs-7.1.1/reference/system-requirements.html , https://rocm.docs.amd.com/projects/install-on-windows/en/latest/about/releasenotes.html
- [S2] HIP C++ language extensions: https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_cpp_language_extensions.html
- [S3] GPUOpen, "How to accelerate AI applications on RDNA 3 using WMMA": https://gpuopen.com/learn/wmma_on_rdna3/
- [S4] LLVM, gfx11 dot-product intrinsics and clang test: https://reviews.llvm.org/D158468 , https://llvm.googlesource.com/llvm-project/clang/+/refs/heads/main/test/CodeGenOpenCL/builtins-amdgcn-dl-insts-gfx11.cl
- [S5] HIP graph management reference: https://rocm.docs.amd.com/projects/HIP/en/latest/reference/hip_runtime_api/modules/graph_management.html
- [S6] HIP graphs how-to: https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/hipgraph.html
- [S7] HIP host memory and memory management reference: https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.3/how-to/hip_runtime_api/memory_management/host_memory.html , https://rocm.docs.amd.com/projects/HIP/en/docs-6.3.1/reference/hip_runtime_api/modules/memory_management.html
- [S8] Microsoft, TDR registry keys (default delay 2 s): https://learn.microsoft.com/windows-hardware/drivers/display/tdr-registry-keys (cited from memory; not fetched)
- [S9] Prior-art survey for gfx1100, with pinned links and licences: `docs/superpowers/research/2026-12-14-gfx1100-prior-art.md` (untracked file in this tree). Its numbers are other projects' own measurements; none was re-run.
