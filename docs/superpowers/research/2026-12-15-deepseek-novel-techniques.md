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
