# GLM 5.3: novel techniques for the RX 7900 XTX (condensed)

The owner ran `ideas-prompt-v2.md` in GLM 5.3 on 2026-12-15 and pasted the answer back. Below is that answer, condensed, with the coordinator's triage against the merged techniques document (revision 2).

## Framing worth keeping

- **The 1.75x envelope means matching the 4090's own byte efficiency.** The 4090's 7.27 ms verify is 1.72–1.83x its own byte time at 1,008 GB/s.
  - **XTX round bytes:** experts 1.79 + dense 2.1 + state 0.06 + KV/indexer 0.05 + lm_head 0.19–0.38 = 4.0–4.25 GB, or 4.7–5.0 ms at 858 GB/s.
  - **Break-even:** without byte cuts, 9.20 ms needs 1.86–1.97x.
- **Prefill needs 54% blended MFU** on the WMMA-only path. GLM's estimate is 9,500–11,300, most likely about 10,500 (85–90% of the floor). That is a little above revision 2's 8,000–9,600.

## Ideas

| # | Idea | Exact | Claimed gain | Triage |
|---|---|---|---|---|
| T1 | **WMMA and VALU on one GEMM at once:** split K, with WMMA taking about 80% and VALU FMA waves the rest | Yes, with FP32 VALU | Ceiling 61.5 → 77–123 T MAC/s; prefill 11–15K | **Kept only as a day-one kill test, expected to fail.** On RDNA3, WMMA is a VALU instruction issued on the same SIMD (Neon's T2 assumes the same), so a sibling VALU loop competes for the same issue slots. GLM's own decision rule: combined ≥ 71 T MAC/s or kill. One kernel, cheap to settle |
| T2 | **Bound-pruned exact argmax:** cluster the 248K lm_head rows (512–1,024 clusters); skip a cluster when centroid·h + r·‖h‖ is below the incumbent; score survivors with the reference row kernel. Same idea on the indexer with per-block key norms | Yes (greedy only) | lm_head 0.09–0.17 GB per forward; indexer 2–4x at 1M | **Keep as an offline test,** expected weak. Neon found bit-plane bounds 50–100% of the top logit in 2,048 dims (N7), and cluster radii have the same problem. Greedy only: sampling needs the top-64. The indexer half overlaps ChatGPT's certified indexer search and threshold-carry (#7) |
| T3 | **Lazy verify:** stream the spine's experts first and load a hedge node's experts only once its parent is accepted | Claimed yes | 5–12% of round bytes | **Dies.** Acceptance is known only after the last layer and the lm_head, so a single pass can't condition layer-l expert loads on it. A spine-then-hedge split needs a second pass, which re-reads about 2 GB of dense weights |
| T4 | **Draft under verify:** during the verify tail (layers 37–39 and the lm_head), run the drafter on the K most likely anchors, reading its weights once; on a hit the next tree is ready | Yes; proposals only | 0.15–0.5 ms per round (2–5%) | **Keep as a candidate.** Related prior art: PEARL (pre- and post-verify overlap). The anchor is the target's bonus token, which is unknown until the lm_head, so the guess covers both the stop position and the bonus token. The tree log's `p8` and the anchor statistics give an offline hit rate first |
| T5 | **Commit fold:** fold the GDN and KV commit into the tape | Yes | 0.3–0.45 ms per round | **Design rule, in a corrected form:** the accepted prefix is known only at the end of verify, so commit can't start per layer during verify. It can run beside the next drafter pass, since both depend only on the acceptance. Merge with ChatGPT's owned-stripe commit |
| T6 | **Sensitivity-weighted requant (lossy):** dense down to about 2.5 bit, hot experts up and cold down, byte-neutral | Gate B | −8–11% round bytes | **Already in our plan in another form:** Phase 1's mixed track (`mixed-plan` with the routing profile) moves hot and cold experts. The dense downgrade is new but lossy, with zero margin at 148. Park |
| T7 | **Arithmetic IQ3 dequant:** magnitude = 8·idx + 4 + 2·(idx==7) instead of the LDS LUT, plus the scale in the epilogue and write bursts | Yes | 30–50% of VALU/LDS pressure | **The arithmetic part dies.** IQ3_XXS stores an 8-bit index into a 256-entry table of magnitude 4-tuples, not a 3-bit index per weight, so the 1 KB table stays. Scale-in-epilogue is standard. Write bursts are minor |

## Carried forward

- **Collectors:**
  - T1: VALU+WMMA co-issue microbenchmark, day one, expected kill.
  - T2: offline lm_head cluster-bound skip rate; kill below 40%.
  - T4: offline anchor hit rate from the tree log.
- **Design rule:** commit runs beside the next drafter pass, with owned stripes (ChatGPT #5).
