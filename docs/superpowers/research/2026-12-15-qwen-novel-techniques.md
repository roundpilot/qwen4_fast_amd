# Qwen 3.8 Max: novel techniques for the RX 7900 XTX (condensed)

The owner ran `ideas-prompt-v2.md` in Qwen 3.8 Max on 2026-12-15 and pasted the answer back. Below is that answer, condensed, with the coordinator's triage against the merged techniques document (revision 2) and the other outside lists.

## Verdict worth keeping

- **Exact prefill at 12,069 is "borderline to unlikely":** most likely 10.8–11.6K with ideas 1 and 2.
  - 33 / 61.5 = 53.7% blended MFU.
  - If non-GEMM work takes 10–15% of prefill, the GEMMs alone must run at 59.7–63.1% of peak, which is "very high for a dequantising 3-bit kernel on RDNA3 without assembly".
- **A crisp day-one test:** a GEMM fed from IQ3_XXS weights must sustain at least 34–36 T MAC/s effective WMMA throughput. If it doesn't, exact 12,069 isn't credible. **Adopted as a collector.**

## Ideas

| # | Idea | Exact | Claimed gain | Triage |
|---|---|---|---|---|
| 1 | **Fragment-order repack with exception-split BF16 dequant:** IQ3 weights stored offline in WMMA B-fragment register order; base pattern for 4·(2k+1), a select for 62, sign by XOR; no LDS | Yes | +10–18% prefill | **The bit trick rests on a misreading** (as GLM's T7 did): IQ3_XXS stores an 8-bit index into a 256-entry table of 4-magnitude tuples, not 3-bit codes per weight. Offline repacking into fragment order is known (Marlin, ExLlamaV2 layouts). **Design rule for the fast-path kernels,** not a technique |
| 2 | **Scale factored out of the WMMA inner loop:** accumulate raw grid products per 32-weight scale block, then one scale FMA per output | Yes | +8–15% prefill | **Known** (llama.cpp MMQ applies scales to partials), and already the plan for the fast-path GEMMs. Design rule |
| 3 | **Diagonal-batched WMMA for tiny expert jobs:** 16 unrelated (token, expert, row) dots in one tile, keeping only the diagonal | Yes | 0.5–1.0 ms per round | **Dies.** It wastes 15/16 of the MACs: about 129 G MAC per round, around 2 ms at peak, which is the byte time it aims to save. The int8 multi-row dot path (prior-art F2) already reaches near-bandwidth at 1–5 rows, and the persistent tape removes the dispatch overhead it targets |
| 4 | **Lossless entropy-coded expert tiles** with a GPU rANS decoder | Yes | 0.2–0.4 ms per round at 2.75 bits | **Expected to die on entropy.** IQ3_XXS grid indices are designed for near-uniform use, and signs are near 1 bit each. **Cheap offline check:** the entropy of indices and signs from the GGUF; kill above 2.9 bits |
| 5 | **Drafting under the verify tail,** started from the layer-36 features | Yes (proposals only) | 0.3–0.7 ms per round | **Same idea as GLM's T4;** merged. The next block's anchor is the target's bonus token, unknown until the lm_head, so the guess must cover it. The offline hit rate comes from the tree log |
| 6 | **GPU-resident greedy commit,** with the host as observer | Yes | 0.1–0.3 ms per round | Covered by the round train (#3) and the persistent tape; a design detail |
| 7 | **Branch-and-bound greedy lm_head** with per-dimension min/max cluster bounds | Yes (greedy) | 0.05–0.22 ms | **Same family as GLM's T2,** Fable's N7 and ChatGPT's lm_head certificate. One shared offline skip-rate test; expected weak in 2,048 dims |

## Carried forward

- **Collector:** IQ3_XXS-fed WMMA GEMM rate, with a keep/kill line at 34 T MAC/s.
- **Offline checks:**
  - the entropy of IQ3_XXS indices and signs
  - one shared lm_head bound skip-rate test (with GLM's T2)
- **Design rules:** fragment-order repack; scale applied per block to the partials.
