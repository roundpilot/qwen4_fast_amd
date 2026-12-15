# Neon (Gemini app) review of `2026-12-15-amd-novel-techniques.md`

The owner ran this review in the Gemini app on 2026-12-15 and pasted the answer back. It is a design review of Fable's N1–N8, the 1M memory plan and the final verdict. Neon had no repo access; it used the facts in Fable's document. The comparison with Neon's own list is still pending.

Checked here so far:
- The LDS figure: Fable's line 68 says 12 MiB (192 x 64 KiB); gfx1100 has 48 WGPs x 128 KiB = 6 MiB.
- The N3 expert counts: 38.3 at T=8 and 64.7 at T=15 under the document's own rule.
- The N4 sign-flag point: the Phase 1b plan already switched to the biased all-unsigned form.
The rest is unchecked.

## Highest build-time traps

1. **[Critical] N4:** the IU4 WMMA sign flag covers the whole B matrix, so signed high and unsigned low nibbles can't share a tile. The exact fix is a +128 bias with a -128·Σw correction per block, plus cross-lane recombination every K=32. The drafter is bandwidth-bound (11.7 MAC/B against a ridge of 71.6), so IU4 gains little there.
2. **[Critical] N1:** chip LDS is 6 MiB, not 12; L2 is 6 MiB. At 192 resident workgroups each gets at most 32 KiB. A 17–19 MB window fits only in the 96 MiB Infinity Cache. Prefetching into LDS breaks flat work-stealing, because the claimer must also be the user.
3. **[Critical] N2:**
   - **Display and timeouts:** with the display on the XTX, a CPU helper preempted for one 15.6 ms tick, or a page fault in the host table, idles all WGPs. That risks aborts, stutter or a TDR.
   - **Polling:** only one thread should poll, at system scope, then copy the reply and signal the others at device scope.
   - **Gate A:** verify must never mutate committed state before a timeout retry.
4. **[Critical] N6:**
   - **Speed:** a scale per 16 activations forces an int32→fp32 epilogue after every IU4 WMMA, plus the IQ3_XXS unpack. Realistic gain is about 1.05x, not 1.26x.
   - **Registers:** accumulator VGPRs double.
   - **Gate B:** the known -4 HumanEval drop alone breaks the 148 floor.
5. **[Important] N3:**
   - **Expert counts:** the document's own 2/3 rule gives about 65 experts per layer at T=15 (+25, not +20).
   - **Round time:** 12.4–13.2 ms, not 11.6.
   - **Break-even:** E2 of about 4.0. The E2 < 2.5 kill threshold would approve a net slowdown.
6. **[Important] N7 and 1M:**
   - **Draft-head saving:** 0.27 GiB is the high plane of all 248,320 head rows. A 98,304-row draft head is 0.105 GiB (Q4_0) or 0.154 GiB (Q6_K).
   - **Bound slack:** the L1 interval bound's slack (about 1.2·s·D) is close to the top-1 logit.

## Per technique, in short

- **N1 load-ahead:**
  - **T=1 bytes:** 2.66 GB, not 2.43, unless the 0.25 GB of state is T=8-only.
  - **Touch loads** must allocate in L2 or the Infinity Cache, and must not be optimised away.
  - **Registers:** above 96 VGPRs per lane occupancy drops from 16 to 12 waves.
  - **Deadlock:** credit starvation can hang until TDR.
  - **Prior art:** FA3, CUTLASS 3, Hazy megakernels, Mirage MPK; for expert prediction, Pre-gated MoE (ISCA 2024).
  - **R12 fix:**
    - One dispatch, with WGPs 0–23 touching and WGPs 24–47 reading, at 4–96 MiB, under concurrent KV and state traffic.
    - Judge the expert predictor by critical-path barrier latency, not recall.
- **N2 mailbox:**
  - **Hide window:** about 114 µs per layer at 858 GB/s, against 128 scattered 72 B host rows. Those cost about 10–13 µs in DRAM misses, 10–30 µs in TLB walks without 2 MB pages, and 5–15 µs over PCIe. It fits only with a busy-spinning helper and no faults.
  - **Paging:** the host table still pages unless locked.
  - **Sampling:** host RNG draws must be serialised per accepted token.
  - **R1m fix:**
    - Use a real large host buffer, with 128 random 72 B gathers per step and the same reply address every time.
    - All WGPs verify a changing checksum.
    - Run 30 minutes under desktop load with the display on the XTX.
    - Pass: p99.9 < 120 µs, zero stale reads, zero aborts.
- **N3:**
  - **Measured verdict:** kill unless (7.17 + p(trigger∧8)·E2) / (t8 + p(trigger)·(t16 − t8)) > 7.17 / t8, with t16 measured.
  - **Prior art:** Sequoia, OPT-Tree, MagicDec, EAGLE-2/3.
- **N4:** R5 bit-equality catches the sign bug. The speed test must run VRAM-cold at the real dflash2_q4 and 4-bit KV shapes, including the bias and recombination. Kill unless at least 15% faster than IU8.
- **N5:**
  - **Status:** sound, the cleanest fit. It also skips about 293 MB of layer-39 experts.
  - **Conditions:** no drafter tap may read layer-39 hidden states for earlier tokens, and elision is off when prompt logprobs or echo are on.
  - **Check:** extend it with a multi-turn continuation (prefill, decode, second prefill).
  - **Novelty:** standard dead-code elimination in graph compilers; new mainly for hand-written kernels.
- **N6:**
  - **Numerator:** 1,109 M MAC after N5, not 1,133. The grid map w = 8m + 4 + 2e is correct, with ±62 clipped to ±60.
  - **Prefill drift:** fast-path prefill diverges from the reference.
  - **Order:** simulate exact per-16 signed int4 rounding plus the clip on HumanEval first (kill below 148). Then microbenchmark, killing it unless 1.5x or better.
- **N7:**
  - **Gate A traps:** FP32 needs directed or outward rounding; Q6_K sub-block scales are signed; pass-2 accumulation order must match.
  - **Verify union:** at T=8 the union across tokens wipes out the saving.
  - **Prior art:** Any-Precision LLM (ICML 2024).
  - **Numpy script:** add centred low bits, the 8-token union survivor rate, and draft acceptance with the shared head.
- **N8:**
  - **Units:** 16.0 MiB, not 16.8 MiB.
  - **Compaction buffer:** needs a fixed cap, with an exact full pass on overflow; truncation depends on scheduling and breaks Gate A.
  - **Atomics:** ballot compaction, with one atomic per workgroup.
  - **Fences:** device-scope release and acquire before the final selection.
  - **Verify:** carry the committed threshold for all 8 verify tokens.
  - **R11 test:** abrupt regime shifts, measuring the second-pass rate (under 5%) and the overflow rate (under 2%).

## 1M memory plan

- **Total:** 21.03–21.14 GiB, not 20.9. The leftover against the 21.5 GiB WDDM floor is only 0.36–0.47 GiB, before runtime, fragmentation, prefill workspace, N8 buffers and N4 metadata.
- **[Critical] 32-bit offset overflow:** the 1M KV is over 4 GiB, so int32 offsets wrap at about 372K tokens and uint32 at about 745K. All KV and indexer byte offsets must be 64-bit.
- **Testing:** fast path against fast path can't catch 1M addressing bugs. Add a host exact-attention check on the live KV, at positions above 750K.

## Final verdict

| Estimate | Neon's view |
|---|---|
| Base, +N2, +N1, raw-decode and prefill-band numbers | Consistent; raw decode is 184–248 with the corrected T=1 bytes |
| +N3 HumanEval | Overstated: about -7% to +7% |
| +N6 prefill | Overstated |
| Exact 12,069 prefill out of reach | Agreed |
| 148/164 margin | Zero; FP32 order drift alone risks ±1–2 |
| Peak 1,230 | Under-analysed: sequential GDN depth at T=64 is unpriced and must be chunk-parallel |
| HumanEval 780 | Rests mainly on the base persistent kernel landing near the low end of its byte-time band |
