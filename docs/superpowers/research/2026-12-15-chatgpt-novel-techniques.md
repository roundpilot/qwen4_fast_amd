# ChatGPT: novel techniques for the RX 7900 XTX (condensed)

The owner ran `ideas-prompt-v2.md` (with the checked facts and the "don't repeat" list) in ChatGPT on 2026-12-15 and pasted the answer back. Below is that answer, condensed, with the coordinator's triage against the merged techniques document (revision 2).

## Budgets ChatGPT derived (consistent with revision 2)

- **Prefill 12,069:** about 33 T MAC/s, or 53.7% of the FP16 WMMA peak. 8,000–9,600 tok/s is 35.6–42.7%, so 1.26–1.51x is still needed. Weight bytes for a full prefill are about 14.2 GB (16.6 ms), so prefill is a compute-utilisation problem, not bandwidth.
- **HumanEval 780:** a round is 9.197 ms; minus draft and commit (1.37 ms), verify gets 7.83 ms. Bytes at U = 38 are 3.82–4.00 GB, or 4.46–4.67 ms. So verify must run within 1.68–1.76x of byte time. At the upper dense figure and 1.75x, that's about 752 tok/s.
- **Verdict:**
  - Exact prefill: "physically yes, a stretch target, not an expected result".
  - HumanEval: possible with a tiny margin.

## Ideas

| # | Idea | Exact | Claimed gain | Triage |
|---|---|---|---|---|
| 1 | **Certified indexer search:** product-quantise the indexer keys (4 × 32-dim subspaces, 256-entry codebooks) and store rounded-up residual norms. Bounds ŝ ± Σ‖q_m‖·ρ give a safe upper bound. Read exact keys only for candidates whose upper bound reaches the running 512th exact score; ties kept, with outward rounding | Yes | 1M: 330 MB full scan down to 81–129 MB if 10% of candidates survive, about 0.23–0.29 ms per scan | **Keep as a 1M candidate.** ChatGPT's "×8 for 8 tree nodes" is wrong: a verify scores all window queries in one pass over the keys, so the saving is per step, not per node. It overlaps threshold-carry (#7); the two can combine. Needs a collector: the candidate fraction on real dumped indexer keys. The same certificate on the lm_head is parked, since Neon found such bounds too loose in 2,048 dims (N7) |
| 2 | **WGP-paired expert tiles:** the two workgroups on one WGP take the same expert and token block and neighbouring output tiles, so the activation tile is fetched into WGP-local cache once per pair | Yes | Up to 40 GiB of cache-fill demand removed per prefill. Not DRAM traffic, and the real effect is unknown | Overlaps Neon's T5 shader-array affinity, folded into grouped MoE (#6). The gain depends on tile width; wide N-tiles already reuse activations. It needs `s_getreg` placement, which the builtin check covers. **Keep as a prefill collector:** cache counters for paired against unpaired on one MoE projection |
| 3 | **Indexed routed-activation gather:** experts read the original activation rows through their token list, with no expert-contiguous copy | Yes | 2.68 GB of writes per 2K prefill, about 3.1 ms (1.8%) | **Design rule for grouped MoE (#6),** not a technique. Known idea (indirect GEMM), cheap to adopt |
| 4 | **Expert base-address phase colouring:** pad each expert's start to a different 256 B phase within 4 KiB, to avoid channel or partition camping | Yes | About 1 ms per round if the streams run at 700 rather than 858 GB/s | **Keep as a cheap collector:** sweep phase permutations in the streaming test. Worth it only if streams fall short of 858 GB/s |
| 5 | **Owned-stripe GDN commit:** each workgroup owns a contiguous state stripe, applies the accepted path's updates in order in registers, and writes once. Floor about 0.147 ms against the 4090's 0.35 ms commit | Yes | About 0.2 ms per round (+2.2%) | **Design rule for the fast-path commit.** The 0.35 ms on the 4090 covers more than GDN, so recheck the split when the AMD commit is measured |

## Carried forward

- **Collectors:** C-PQ (candidate fraction from real indexer keys); WGP-pair cache counters; the expert address-phase sweep.
- **Design rules for the Phase 2 plan:** indexed-A gather in grouped MoE; owned-stripe GDN commit.
