# Mythos 5.2 (fresh Claude Code session): novel techniques for the RX 7900 XTX (condensed)

The owner ran `ideas-prompt-v2.md` in a fresh Claude Code session on Mythos 5.2 on 2026-12-15 and pasted the answer back. Mythos checked parts of the LLVM source:
- `v_dot2acc_f32_f16` is a VOPD component on GFX11.
- `__builtin_amdgcn_fdot2` needs dot10-insts, which gfx1100 has.
- WMMA operands are 8 VGPRs per lane for A and B, 8 for C.

Not checked: the VOPD pairing rules, dot5-insts on gfx1100, and its 64-lanes-per-CU-clock model.

Triage is against revision 2 of the techniques document and the other outside lists.

## Shared arithmetic

- **Lane-op budget:** the 3-bit weight stream at 858 GB/s is 2.24e12 weights/s. Assuming 1.54e13 lane-ops/s, that leaves 6.9 lane-ops per weight for dequant and MACs together at byte rate (13.7 if every op dual-issues).
- **Stage overhead:** a T=8 pass is about 4.55 ms of bytes over 240 stages, about 19 µs per stage. 3–5 µs of overhead per stage is 16–26% of that.

## Ideas

| # | Idea | Exact | Claimed gain | Triage |
|---|---|---|---|---|
| 1 | **Integer-coded weights, scale after the sum.** Per sub-block: 2 KiB LDS tables of grid magnitudes and signs (XOR), FP32 sums of ±m·x, then one FMA applies d·(2s+1)/4. For prefill WMMA, (2s+1)·m ≤ 1,922 < 2,048 stays an exact FP16 operand, and d is applied every 256 columns | Yes, and more exact than scaled FP16 operands, which round each weight (22 significant bits needed, 11 kept) | Takes the T=8 expert stream off the compute bound; about 0.5 ms per round | **Keep, as a design rule with an exactness argument.** It is the strongest form of Qwen's and GLM's scale-folding ideas, and it flags a silent Gate B loss in any path that feeds scaled FP16 weights. **Collector:** host dequant comparison against the float32 reference, plus one expert product on the GPU against float64 |
| 2 | **Dual-issued `v_dot2acc_f32_f16` as the main MAC primitive for T ≤ 8,** with two independent chains so the compiler pairs them | Yes. Each token's arithmetic is independent of T, so T=1 and T=8 match by construction (Gate A) | Up to 2× MACs against half-filled WMMA tiles at T=8; 1–4% of prefill | **Keep as a day-one microbenchmark:** compile, disassemble, count `v_dual_dot2acc`, and time against WMMA. The batch-invariant Gate A property is valuable on its own. The risk is pairing without assembly |
| 3 | **Publish-once dataflow:** write-once activation blocks at fresh addresses, ready counters, ordinary cached loads, no stage barriers; 3 joins per layer | Yes, if the coherence argument holds | 0.36–0.60 ms per pass | **Chains instead of barriers** is already the task tape. **New:** fresh addresses as the coherence mechanism (no stale L0/GL1 lines, no invalidates). **Collector:** 10^7 cross-WGP handoffs, in place against fresh lines |
| 4 | **Lazy commit:** keep the accepted tokens' k, v, α, β, and apply them in the next verify's state-read stage before its node reads | Yes, bit-identical; flush before a snapshot | About 0.25 ms per round | **Keep. The best form of the commit idea** (beats ChatGPT #5 and GLM T5): the state is read once anyway |
| 5 | **Draft-only shortlist head:** context tokens, the previous verify's top-64 per node, and 4,096 frequent tokens; about 8K rows, 6.3 MB, cache-resident | Yes (proposals only) | About 4% of the round, if acceptance holds | **Candidate.** The static part is known (FR-Spec, VocabTrim); seeding from verify logits is new. The plan's draft head is already 98,304 ids (0.105 GiB), so the saving is smaller than against the full head. **Offline test:** shortlist coverage of accepted draft tokens in the tree logs; go at ≥ 99% |
| 6 | **Compressed-operand prefill GEMM:** activations in LDS (gathered by token index), weights decoded from 3-bit straight into registers | Yes, with #1 | Operand traffic 512 → 82 MB per dense GEMM | **The weights-compressed-to-registers half is known** (Marlin, MMQ). The operand-rate argument (2.07 TB/s needed into registers at 54% of peak) is the reason prefill needs it. Design rule. **Go/no-go:** ≥ 75 TFLOPS with dequant included |
| x1 | **Skip the indexer at ≤ 2,048 tokens of context:** 512 groups of 4 cover everything | Yes, if indexer scores only select | About 10 stages per pass on HumanEval-length contexts | **Keep, cheap.** Check in the code that scores don't bias attention |
| x2 | **Layer-0 projections once per unique token id** in prefill | Yes | 0.5–0.7% of prefill MACs | Minor |

Its "considered and rejected" list matches our triage:
- Product-table GEMM.
- The CPU as a second byte path.
- lm_head bound pruning: bounds roughly 10× too loose in 2,048 dims.

## Prefill verdict

About 1-in-4 odds for exact 12,069. Non-WMMA work must drop to ≤ 0.86× WMMA time, and its floor is 0.36–0.48×. That means 73–87% of all cycles productive, with 41% of the work in small ragged expert GEMMs.

**Go/no-go:** a register-only FP16 WMMA loop must measure ≥ 105 TFLOPS, or stop. The Phase 1 risk check R5 measures the raw WMMA rate, so the home run answers this.

## Carried forward

- **Day-one microbenchmarks:**
  - dot2acc pairing and rate
  - register-only WMMA ≥ 105 TFLOPS (via R5)
  - compressed-operand GEMM ≥ 75 TFLOPS
  - the publish-once handoff stale-read test
- **Design rules:** integer-coded weights with the scale after the sum (exactness); lazy commit; compressed-operand prefill GEMM.
- **Candidates:** shortlist draft head; indexer bypass at ≤ 2K context.
