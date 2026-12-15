# SoloSpec (NVIDIA, 2026-12-14): what applies to the RX 7900 XTX port

Source: https://nvlabs.github.io/SoloSpec/downloads/SoloSpec.pdf, read 2026-12-15 by text extraction. Published one day before these notes, so it is prior art, not one of our novel techniques. Code: https://github.com/NVlabs/SoloSpec, **MIT licence** (checked 2026-12-15; third-party pieces listed under `LICENSES/`). Code can be adapted with the notice kept. Relevant files: `pytorch/solospec/litetree_head.py` (the scorer: top-20 children per position and predecessor slot, using the drafter's hidden state and the target's input embeddings), `litetree_kernels.py`, `litetree_replay.py` (records greedy tree runs for offline evaluation). The scorer's training code lives in NVIDIA Model Optimizer PR #3714 (https://github.com/NVIDIA/Model-Optimizer/pull/3714; its licence is not checked yet). No AMD/ROCm support and no Qwen4 adapter in the repo.

## What it is

The frozen target model drafts for itself through a LoRA on its attention projections and, in hybrid models, its GDN projections:
- The draft pass has the LoRA on and a bidirectional mask inside the block.
- The verify pass has the LoRA off and a causal mask, so the output distribution stays exact.

Both passes share the weights, the KV cache and the recurrent state, so no drafter model and no drafter cache are needed. Results are at batch size 1: up to 3.7x over AR and 1.5x over DFlash.

## Numbers closest to our model

- **Accepted length on Qwen3.6-35B-A3B (hybrid MoE):** about 5.6 (5.0 to 6.5) for SoloSpec against about 3.0 for DFlash/DFlash2, at temperature 1 (Fig. 6).
- **Speed lead on MoE:** only 5 to 9% on Qwen3.6, level with MTP on GB300. On MoE a block costs 3.2 to 3.7 AR steps against 2.0 to 2.8 on dense targets, because it reads the union of the experts its tokens pick. This is the same expert-union cost our design calls U.
- **Cost model (eq. 6):** speedup ≈ AL / (c_draft + c_verify), with costs in AR steps. The draft pass is 34 to 47% of a block on short prompts.

## Borrowable without retraining our drafter

1. **Parent-aware tree re-ranking (LiteTree, sec. 3.2.1).**
   - A block-diffusion drafter gives one marginal per position, so every node at depth j gets the same children whatever its parent. DFlash2 has the same property.
   - An oracle that re-ranks the drafter's top-20 candidates given the parent raised accepted length by 9 to 14% at the same node count.
   - Their learned 2-gram head (2.5 to 8.7M parameters) gave +2 to 11% decode speed, and trains in 8 to 20 minutes on one GPU.
   - For us: a small parent-conditioned re-ranker for the DFlash2 lattice tree, trained offline from logged trees of our own target.
2. **Prediction carry (sec. 3.3).**
   - The verifier's distributions at rejected positions seed the next draft: +2 to 4% accepted length with a drafter trained for it, about half that otherwise.
   - For us, without retraining: use the verifier's top-k at the first rejected position as extra branches in the next round's tree.
3. **Tree size chosen by the cost model.** Trees grow while verification stays bandwidth-bound (+ up to 32 nodes, sec. 8.2). This supports our window sizing by expert-union cost (D4).

## Needs a SoloSpec adapter for Qwen4 (watch item)

- **Self-drafting as a whole.** Accepted length is about 1.9x DFlash2's on Qwen3.6-35B-A3B. There's no Qwen4 adapter; Qwen3.6's is marked "coming soon". Training one takes on-policy LoRA training on the frozen 35B model (rank 512, then compressed with SVD), which isn't practical on a 24 GB consumer AMD card.
- **Block-shared expert routing in the draft pass (app. A.3).** All rows of a draft block share one expert set, with weights that favour early rows: +13 to 17%. This only applies when drafting through the target. Verification keeps full routing, so it stays exact.
- **Lower-precision drafting (+5 to 12%) and sparse attention in the draft (+8 to 35% at 128K).** These apply to self-drafting. For DFlash2 the equivalents are its Q4 head and sliding window, which we already have.
- **One-pass schedule (sec. 3.6).** Verify block i and draft block i+1 in one forward pass: up to 43% faster than two passes, but it needs an adapter trained for it. Our N3, sixteen-column rounds, is the drafter-model analogue.

## Recommendation

Add items 1 and 2 to the merged novel-techniques list as borrowed techniques, labelled prior art. Keep self-drafting as a watch item: if NVIDIA publishes a Qwen4-35B-A3B adapter, measure its accepted length against DFlash2 on Heretic-v3, since MoE union cost limits its gain.
