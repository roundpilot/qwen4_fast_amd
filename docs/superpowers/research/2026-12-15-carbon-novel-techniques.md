# Gemini Carbon: novel techniques for the RX 7900 XTX (triage)

Carbon ran `ideas-prompt-v2.md` through the Gemini CLI on 2026-12-15, on a code-only copy of the repo (`csrc/` and `tools/`, no docs), so it could check facts in the code but couldn't see the other models' ideas. Its full answer is in `2026-12-15-carbon-novel-techniques-raw.md`. Triage is against techniques revision 3 and the other outside lists.

| # | Idea | Exact | Claimed gain | Triage |
|---|---|---|---|---|
| 1 | **Elastic vertical SwiGLU slicing:** the intermediate 512 is split into two 256 slices for the 9 heaviest of the 39 active experts at T=8; h = SiLU(gate)·up stays in WGP LDS (≤ 16 KiB at 8 tokens), and down reads it from there | Yes | 0.46–0.61 ms per round | **Mostly covered** by fused stages (#1) and grouped MoE (#6). New detail: slicing heavy experts across two workgroups to balance 48 WGPs. Fold in as a scheduling note |
| 2 | **Deferred GDN commit,** applied in the next verify's state read; keeps the per-node update vectors (7.5 MiB) | Yes | 0.33–0.42 ms per round | **Duplicate** of Mythos's lazy commit (rule K5). Storing u_j instead of recomputing is an equal variant |
| 3 | **Frequency-sorted lm_head:** a 32K-row hot prefix kept in the Infinity Cache; the draft head runs on the hot prefix plus a context tail | Yes (proposals only) | 0.37–0.52 ms per round | **It assumes the drafter uses the target lm_head,** but the AMD plan's draft head is a separate 98,304-id Q4_0 head (0.105 GiB). The draft part merges into the shortlist candidate (#19, FR-Spec family). The target-side residency saves only about 26 MB, 0.03 ms, per round |
| 4 | **A 16 KiB pre-signed, halved-magnitude IQ3_XXS LDS table** (grid byte × 4 sign bits → four signed int8, |m|/2 ≤ 31), feeding `sudot4` on exactly 1–8 token columns, with no padding | Yes, integer | 0.38–0.60 ms per round | **Keep.** A concrete int8 form of rule K1 for the few-column path, and the `sudot4` side Neon asked to benchmark against dot2acc. Watch the LDS bank conflicts Neon flagged |
| 5 | **KV-group union gather in QSA verify:** the 8 nodes' top-512 lists overlap 65–85%, so dedupe them into a union of about 900 groups staged in L2, with per-node indirection keeping each node's order | Yes, if each node's sum order is kept | 0.15–0.32 ms at T=8; 1.5–3.5 ms at T = 32–128 | **Candidate.** Check whether the reference already shares gathers across nodes. It helps peak and long context more than HumanEval |
| 6 | **Prefill: decode each weight once into a 16 MiB FP16 ring in the Infinity Cache** (exact integers up to ±961), with `permlanex16` dual tiles and expert tiles in steps of 16 instead of 64 | Yes (FP16, not BF16) | 31–37 ms of prefill | **Keep as a measured alternative** to decoding into registers (Mythos #6, rule K3). Decode once costs IC traffic; decode in registers costs VALU per N-tile. The compressed-operand GEMM task should time both. The step-16 expert tiling is a real padding cut (claimed +47.7% → +9.8% at N = 64 granularity): fold into grouped MoE |
| 7 | **GDN prefill:** state sliced across all 96 CUs, held in VGPRs; FP32 state split into two BF16 halves for WMMA; the 64×64 triangular inverse by a few nilpotent-product WMMA steps | Order changes (Gate B, prefill only) | 15–19 ms of prefill | **Phase 2 design option, effort L.** It needs the non-GEMM prefill timing collector Neon asked for. Related to Neon's killed T4 |
| 8 | **Skip the QSA indexer for prefill positions below 2,048:** ≤ 512 groups are visible, so all are selected | Yes | 4.5–6.0 ms | **Duplicate** of Mythos's indexer bypass. Fable found the reference already runs dense up to position 2,051 (rule K8), so there's no gain over the baseline |

## Prefill verdict

Carbon is the most optimistic model: "barely yes in theory". It estimates 12,340–13,200 tok/s at a full 2.5 GHz, and 11,770–12,340 with clock droop, provided its #6, #7 and #8 all land.
- Its #8 is already in the baseline, which moves the estimate down by about 5 ms.
- The result still lands on the razor's edge: about 11,800–12,300.
- It agrees with the others that exact 12,069 isn't reachable without large prefill wins.

## Carried forward

- **Into revision 4:**
  - #4 (pre-signed LUT + few-column `sudot4`)
  - #5 (KV union gather, checking whether the reference already shares gathers)
  - #6 (decode-once ring as a compressed-GEMM variant, plus step-16 expert tiles)
  - #7 (GDN prefill option, Phase 2)
  - #1 (heavy-expert slicing note)
- **Already merged:** #2 (lazy commit), #3 (draft shortlist), #8 (rule K8).
