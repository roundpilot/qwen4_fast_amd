# Grok: novel techniques for the RX 7900 XTX (condensed)

The owner ran `ideas-prompt-v2.md` in Grok on 2026-12-15 and pasted the answer back. Triage is against the checked facts in revision 2 of the techniques document.

**Verdict:** exact 2K prefill isn't reachable: about 9,500–10,800 tok/s after aggressive fusion. That agrees with the other models. No technique survives triage.

| # | Idea | Claimed gain | Triage |
|---|---|---|---|
| 1 | **Magnitude-clustered IU4 tiles:** 16×16 weight tiles stored so their values share one magnitude class, with one sign broadcast per tile | 15–22% off verify | **Dies.** Magnitudes and signs are per weight. One K permutation is shared by every output row of a tile, so the rows can't all be brought to one class. 62 is 8.2% of grid bytes, not rare |
| 2 | **WGP-private GDN state in LDS, double-buffered** | 1.5–2.5 ms per round | **Dies.** 60 MiB of state against 6 MiB of LDS on the whole chip; a per-layer slice (43 KiB per WGP) is already over the 32 KiB cap. Verify reads the state once and doesn't write it: about 60 MiB, around 0.07 ms, not milliseconds |
| 3 | **Host AVX-512 PLE gather,** posted in 2 KiB micro-batches | 8–12% prefill | **Dies on arithmetic.** A 2K prefill needs 2,048 × 16 × 72 B = 2.36 MB of PLE rows, not 150–180 MB. Host-side gathering is the round train (#3) |
| 4 | **Infinity Cache pinning by first-touching** each union expert's first 64 B | 25–35% of verify weight time | **Dies.** Touching 64 B doesn't load a 1.18 MB expert, and a round reads each expert once anyway. The round's union is about 1.8 GB across 40 layers, not 45 MB |
| 5 | **Depth-first tree verify** with early exit on expert-set deltas | 15–25% verify | **Dies.** Batched verify is what makes the tree cheap. Per-node passes re-read the dense weights, and routing is known only once each layer runs (as with GLM's T3) |
| 6 | **GDN and QSA overlapped** as producer and consumer with `s_setprio` | 10–18% round time | **Dies.** GDN and QSA are different, sequential layers of one forward pass; layer l+1 needs layer l's output |
| 7 | **Shared-expert split-K** with a 16-token tile in LDS | 5–9% prefill | Covered by fused stages (#1) and DeepSeek's split-K note |
