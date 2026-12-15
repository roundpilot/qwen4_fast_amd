# DeepSeek: novel techniques for the RX 7900 XTX (condensed)

The owner ran the first ideas prompt (`neon-novel-prompt.md`) in DeepSeek on 2026-12-15 and pasted the answer back. Below is the answer, condensed, with the coordinator's first triage against the merged techniques document (revision 2, section 1 facts).

## The 15 ideas (DeepSeek's ranking order in brackets)

| # | Idea | Claimed gain | Triage |
|---|---|---|---|
| 1 [5] | **VOPD-paired dequant/dot:** pair scale multiply and integer accumulate as VOPD X+Y | 8–12% prefill if the loop is issue-bound | The compiler forms VOPD pairs itself, and forcing them needs assembly, which the owner has ruled out. It may still help through how the source is shaped. Needs rocprof issue stalls first |
| 2 [9] | **Self-limiting persistent prefill:** `s_memtime` exit near 180 ms, saving LDS and accumulator state for a resume launch | Low single digits | Same family as Neon's T10 self-yield. Prefill stage kernels are far under 250 ms today, so not needed at 2K |
| 3 [8] | **Expert-union Infinity Cache pinning in prefill:** prefetch the chunk's union with cache-global hints, stream the rest | 15–25% of prefill MoE traffic | Grouped prefill GEMMs already read each expert once per chunk, so there's little reuse to pin. Doubtful |
| 4 [7] | **Per-expert token compaction in tree verify** | Up to 2–4x verify GEMM | The engine's grouped MoE already runs each expert on its own routed tokens (prior-art F2). Known |
| 5 [10] | **K-outer WMMA schedule with fused epilogue** | 10–15% prefill | A classic schedule. The fused epilogue is our technique 1 |
| 6 [14] | **LDS-resident GDN state, head-sharded across CUs** | Large non-GEMM cut | Chunked GDN already keeps state on chip per head. The 2 MiB per layer doesn't fit in one CU's LDS. Mostly known |
| 7 [3] | **Indexer output as an LDS bitmap, enumerated with ballot** | 10–15% sparse layers | QSA picks 512 groups. A 1M-token bitmap is 128 KB, more than LDS. Doesn't fit at 1M |
| 8 [6] | **Fused parent–child selector scoring** | 5–10% speculative | The selector is already one kernel (`k_df_selector_tree_iq`). Minor |
| 9 [11] | **Fused hyper-connection epilogue** | 5–8% prefill | Already in our technique 1 (fused wide stages) |
| 10 [12] | **VRAM direct-mapped PLE row cache, with draft-tree lookahead** | Removes PCIe latency from PLE | New for us. It competes with 1M VRAM. Worth a hit-rate collector |
| 11 [1] | **Per-expert WMMA/VALU dispatch inside one verify kernel** (VALU dot below 5 tokens) | 10–20% verify GEMM | A refinement of grouped MoE (technique 6). Cheap to fold in |
| 12 [4] | **Split-K shared expert in verify** | Fills CUs on shallow trees | The tape already splits rows across workgroups. Small; fold into technique 1 if occupancy is low |
| 13 [13] | **3-bit KV, per-channel scales held in the Infinity Cache** (lossy) | 25% less KV | Fallback only. 1M fits at INT4 by revision 2's numbers |
| 14 [2] | **Ballot-classified mask tiles:** skip all-zero tiles, fast-path all-one tiles | 2x on causal attention tiles | Standard FlashAttention practice. Known |
| 15 [15] | **Prefill/decode CU partitioning** with persistent producer/consumer | Workload-dependent | Single-user turns rarely overlap prefill and decode. Low value |

## DeepSeek's floor verdicts, and where they are wrong

- **"Peak 1,230 unreachable":** wrong. It assumes one token per weight pass. Peak is speculative: 23.8 tokens per round in 19.35 ms (measured on the 4090).
- **Prefill 12,069 "plausible":** it uses the FP16 peak without the model's full kernel mix. Revision 2 derives 54–59% of WMMA peak for the products alone, and Fable and Neon both put exact prefill under the floor.
- **1M "most at risk":** revision 2 puts 1M at 20.5–20.9 GiB, inside the budget if the paging threshold is above 21 GiB.

## Worth carrying forward

- **#10:** a VRAM PLE row cache. Needs a hit-rate collector on real prompts.
- **#11:** a per-expert VALU/WMMA split inside grouped MoE.
- **#12:** split-K for the shared expert, if occupancy is low.
- **#1:** VOPD, only as a measurement (issue-bound or not), not as a technique yet.

## Round 2 (corrected prompt v2), condensed with triage

DeepSeek proposed 7 more ideas. None survives as new:

| # | Idea | DeepSeek's claim | Triage |
|---|---|---|---|
| 1 | **Hot routed experts kept in the 6 MB L2,** admitted by router counts, with `s_prefetch` persistence hints | 12–15% decode | Dies. A decode step reads each expert once, so any reuse is across steps. Keeping 4 per layer across 40 layers is about 189 MB, more than the L2 or the Infinity Cache. `s_prefetch` isn't a gfx1100 instruction. Its premise of 4.8 GB per token is also wrong: 5.62 ms is the floor time, while the bytes are 2.56–2.74 GB |
| 2 | **Router-guided tree expansion** under an expert-union limit | 20% more rounds | Same idea as union-priced trees (our #5, Neon's T8). Verify bytes are half dense weights, so the gain is the +1–3% revision 2 derives |
| 3 | **Splitting a verify pass by union size** | 10–15% verify | Dies. A second pass reads the about 2 GB of dense weights again, and experts have no in-pass reuse to protect |
| 4 | **WMMA for the hyper-connection projections** in prefill | 3–4.5% prefill | Part of fused wide stages (#1) |
| 5 | **FP16 accumulation** for expert GEMMs (lossy) | 1.5–1.8x expert GEMMs, reaching 12,069 | Dies. On gfx1100, F16-accumulate WMMA runs at the same 512 ops/clk/CU as F32-accumulate, so there is no rate gain. IQ3_XXS products on IU8 accumulate exactly in int32 anyway |
| 6 | **Split-K for under-filled routed experts** in prefill | About 6% prefill | A scheduling detail of grouped MoE (#6). 256 experts at about 64 tokens each already give enough tiles |
| 7 | **Double-buffered PLE row prefetch** | Negligible, by its own arithmetic | Covered by the round train (#3) |

DeepSeek's prefill verdict: exact 12,069 is "at the edge", about 10,500–11,000 with its exact ideas. That rests on ideas 1 and 6, so it doesn't move revision 2's 8,000–9,600. Its lossy route rests on idea 5, which has no rate gain on this card.
