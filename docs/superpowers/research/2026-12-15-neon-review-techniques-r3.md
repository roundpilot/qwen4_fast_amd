# Neon (Gemini app) review of techniques revision 3

The owner ran `app-review-prompts.md` review 1 in a fresh Neon chat on 2026-12-15, attaching revision 3 and the port design, and pasted the answer back. It is condensed below; every finding is kept. None is checked against the code yet; Fable does that in revision 4.

## Critical

1. **C19's dot2acc bar is impossible.** "10.5 T MAC/s useful at 4 columns" on streamed IQ3_XXS confuses the T=64 whole-step rate (210 G MAC in 20 ms) with a routed-expert kernel rate.
   - **The cap:** at 4 columns the intensity is at most 4 × 256/98 = 10.45 MAC/B, so useful throughput is at most 8.97 T MAC/s at 858 GB/s (10.03 at 960; 7.84 at 3.5 tokens per expert).
   - **What peak needs:** routed experts at T=64 are 64.5 G MAC over 7.0 GB, so about 5.5–7.5 T MAC/s once the 64-column dense work (145.5 G MAC, about 4.2 ms) is counted.
2. **K1, K9, #16, Gate A and C23: FP16 WMMA may not be bit-equal to IU8 or dot2acc.** Neon claims `v_wmma_f32_16x16x16_f16` doesn't reduce with exact IEEE FMA, with measured non-zero error on small mixed-sign integers and K-order-dependent ULP drift. Choosing the primitive by token count could then break Gate A. C23 must enforce on-card bit equality across the three primitives on mixed-sign inputs, not just compare against float64.
3. **#1, K7, C22: publish-once is compared against a strawman.**
   - **Neon's argument:** GL0 is write-through to coherent GL2, and one device-scope acquire on the ready counter already invalidates GL0 and GL1 once per handoff. After that, plain cached loads on reused scratch are safe and keep the hot set in the 6 MiB L2.
   - **The costs of fresh addresses:** across 240 stages they evict L2, and skipping the acquire risks load reordering and false sharing.
   - **Fix:** C22 should compare in-place plain loads behind one acquire, not per-word atomics.
4. **#6 and K2: the fused FFN's LDS is off by 2x.** 16 tokens × 512 × 2 B = 16 KiB holds one FP16 tensor. Gate plus up is 32 KiB, which leaves nothing for K2's activation tile under the 32 KiB cap.
   - **Fix:** compute gate into 16 KiB of LDS and stream up through registers, leaving 4–8 KiB for activations.
5. **K1 against parent 6.2 rule 4 (activations stay Q8_1).**
   - **The deviation:** K1's prefill path feeds unscaled FP16 activations with folded weights up to 1,922. That changes prefill precision against the Q8_1 reference, with zero margin at 148.
   - **Overflow risk:** activations above 65,504 (after HC mixing or SwiGLU) become Inf or NaN, and K1 has no clamp and no Gate B check.
6. **Gaps.**
   - **Dense tensors:** Q5_K, Q6_K, Q8_0 and UD-IQ4_XS are 48% of round bytes and 78% of T=1 bytes, but have no kernel rules or collectors.
   - **`sudot4`:** `v_dot4_i32_iu8`, D1's decode primitive, is never benchmarked against dot2acc or WMMA.
   - **Non-GEMM prefill:** QSA attention at head dim 256 and 30 GDN chunk-64 WY layers have no timing collector, and could exceed the assumed 10–15% non-GEMM budget.
7. **1.4, #7, #18, C30 against parent L1: the top-512 rule.**
   - **The reversal:** revision 3 silently reverses L1's [Call] (exact top-512) towards the reference's 255-bin histogram.
   - **The proof's gaps:** threshold-carry's exactness argument misses scores ≤ 0 (which the reference takes last, in index order) and FP32 bin-boundary rounding around t0.
   - **Rule 2 not mandated:** neither document requires a fixed accumulation order for indexer score dots across T=1 and T=8. A 1-ULP change in `max_score` moves all 255 bin boundaries.
8. **Section 5 and K5: the 1M memory plan.**
   - **The anchor:** it rests on an older 3090 build (21.41 GiB, fixed part 15.46 GiB), 0.85 GiB smaller than the current 4090 build's fixed part (16.31 GiB), without showing the gap is only scratch.
   - **Missing costs:** the +0.1–0.4 GiB fast-path delta leaves out K5's 63 MiB double-buffered state, #6's 32–128 MiB slot buffer, K7's non-reused scratch, and the Windows HIP runtime.

## Important

1. **#8: the two-workgroups-per-WGP shape spills.** 4 waves at ≤ 96 VGPRs is 2 waves per SIMD32. Each FP16 WMMA tile needs 24 VGPRs before unpack state, so a 96-VGPR cap forces spills. Test 2–4 waves per SIMD at 128–192 VGPRs (C9) before ranking it #9.
2. **C21's prefill bar:** 75 TFLOPS meets 12,069 only with ≤ 10% non-GEMM time. At 15% it gives 11,507 (78.7 TFLOPS needed). A single 256 MiB slab also hides ragged MoE shapes, gather bank conflicts (K4), SwiGLU register pressure and clock throttling.
3. **C20's 105 TFLOPS bar assumes about 2.5 GHz.** Sustained WMMA at 355 W often runs 2.1–2.3 GHz (103–113 TFLOPS peak). Log the live SCLK over a multi-second run, or risk a false kill.
4. **#16 is ranked #4 without beating `sudot4`.** Dual dot2acc needs even/odd VGPR destination parity and conflict-free banks, which the allocator often breaks when IQ3 unpack and int-to-half2 conversions interleave. `sudot4` takes packed int8 directly, with exact int32 sums.
5. **#6's fixed-slot sum is mandatory Gate A batch invariance for MoE.** Promote it to rule K10, leaving LDS FFN fusion and queue sorting in the ranked list.
6. **Order against gain per effort:**
   - **#2** (+2.5–3% on an out-of-reach floor) sits above decode levers.
   - **#3** (effort L, an unpinned 10.73 GiB mapping, WDDM jitter) sits above S or S–M wins: #5 (union-priced windows), #7 (1.2–2 ms per round at 1M), #20 (a 10-line loader change, up to 1 ms per round).
7. **#10 and C10: nontemporal loads.**
   - **Neon's claim:** bypassing the Infinity Cache needs `dlc=1` (`slc` targets L2, `glc` targets GL0), and `__builtin_nontemporal_load` needs `ext_vector_type`, not HIP's `uint4`.
   - **The test:** C10 must check the bits in the disassembly and use a realistic read+write set (60 MiB of state plus 20 MiB of KV).
   - **Arithmetic:** 0.13 GB at 858 GB/s is 0.152 ms. K5 already cuts state traffic from 180 to 120 MiB.
8. **#3, section 4, C3 and C4: realism.**
   - **C3:** on an idle 32 GB machine, Windows keeps the whole 10 GiB file in standby RAM, hiding multi-millisecond NVMe faults that real RAM pressure causes.
   - **C4:** it false-passes on a static desktop unless an animated window or video runs at native refresh.
   - **Prefill split:** the multi-launch prefill must flush WDDM submissions between layer groups, so they don't coalesce into one packet over 250 ms.
9. **K5's reason is wrong.** "Layer 0 runs before that reply" needs only 2 MiB of double-buffering. Double-buffering all 60 MiB is needed only if verify must stay retryable after an abort past layer 0. Either state that reason, or save 58 MiB.
10. **#11's arithmetic:** break-even E2 = (0.7798 × 2.9)/0.7 = 3.23, not 3.6. And t16 = 12.1–13.2 ms undercounts. The 4090 pays +4.25 ms, so a realistic XTX t16 is 13.2–14.7 ms, putting break-even E2 at 4.5–6.1.
11. **K2 and C21 skip two costs:**
    - **IQ3_XXS lookup bank conflicts:** the 1,024 B grid, read at random from LDS, conflicts heavily unless replicated or lowered to register or L0 operations.
    - **WMMA VGPR bank conflicts:** `vgpr % 4` collisions cost about 6% (34 against 32 cycles), plus partial-lane masking hazards.
12. **No fallback if R1b fails.** There is no ranking or verdict for falling back to standalone fused kernels (D1(b)), though #1, #3, #4 and K6 all depend on the persistent tape.
13. **Missing exact S-effort win:** fuse argmax and top-64 into the lm_head epilogue. That removes a 63.6 MiB FP32 logit write and read at T=64, and 8 MiB at T=8.

## Minor

- **Settled facts marked assumed:** Navi 31 has 6 SEs and 12 SAs, 256 KiB GL1 per SA, 32 KiB GL0 per CU, 6 MiB L2 and 96 MiB MALL. `s_setprio` and `s_getreg` exist as LLVM builtins.
- **Expert size:** 11.28 GiB for 10,240 experts is 96.3 B per 256 weights, not 98. Check where the d scales live (C16).
- **HC traffic:** 5.37 GB (6.26 ms), not 5.1 GB. One residual read and write per sublayer remains under fusion. Fused norm and quant reductions need a batch-invariant tree.
- **3.1 ms per 2K chunk** is 1.84%, not 1.5%.
- **"41% in small expert GEMMs"** includes the full-width shared expert. Routed experts are 36.4%, averaging 64 tokens per expert at 2K.
- **1M indexer keys:** 346 MB (0.403 ms), and the PQ first pass is 15.7–21.0 MB with residual norms.
- **Shortlist saving:** 0.120 ms (1.31%), about 0.6% net at 99.8% coverage. C27 needs per-node top-64 that may not be traced.
- **#17** is effort M–L for 0–3% and is over-ranked above S-effort #10 and #20.
- **Drop C24:** VALU+WMMA co-issue is impossible, since WMMA runs on the same SIMD datapaths.
- **If R9 triggers MTP** (blk.40, +541 MiB): #5, #11, #17 and #19 don't apply. #2 must be checked against blk.40's inputs, and 1M rises to 21.0–21.4 GiB.
