# Critic and diversity: more abstract variety, or redundant neurons?

Question (user, 2026-12-06): the critic runs end closer to the energy setpoint, and some have
fewer pixel scenes. Either (H1) energy steers the agent to scenes that differ in abstract
content but less in pixels (wanted), or (H2) energy trains the network to spread the same content
over more neurons (unwanted; kl_val should already prevent it). How do we tell them apart?

**Measure.** The diversity of a set of frames at a layer is the effective number of directions
their layer outputs span: the participation ratio PR = tr(G)^2 / tr(G^2) of their Gram matrix
(order 2), and the eigen-entropy (order 1). Both depend only on the shape of the spectrum.
`tools/probes/layer_diversity_probe.py` reports both per block.

**Laws (`LAWS.bend`, checked with `bend PROOF.bend --check-only`; a deliberately false variant
fails).**

- **H2, redundancy (laws 1-3).** Duplicating every neuron doubles every Gram entry, so tr(G)
  doubles and tr(G^2) quadruples, and PR does not change. Example: frames (1,0,0), (1,1,0),
  G = [[1,1],[1,2]], duplicated G' = [[2,2],[2,4]]: 36 x 7 = 9 x 28. Spreading the same content
  over more units cannot raise this diversity.
- **H1, the data under one fixed encoder (laws 4-7).** The encoder's features are
  (p1 + p2, p3). Set A, (1,0,0) and (0,1,0), is more diverse in pixels (PR 2 against 9/7) and
  less in features (PR 1 against 9/7) than set B, (1,0,0) and (1,0,1). Pixel diversity and layer
  diversity can move in opposite directions while the encoder is unchanged.

**What follows for the measurement.**

1. A rise in layer diversity is never redundancy (H2). It comes from new content, either in the
   frames (H1) or in what the encoder extracts.
2. To separate the data from the encoder, hold one fixed. Run each run's visited frames through
   the *base* model (`--checkpoint base --frames-from RUN`). A higher deep-layer diversity for
   the critic run is H1: it visited more abstract variety.
3. H2 shows as more active neurons (or a higher per-neuron energy share) at a flat layer
   diversity on the same frames, base against trained checkpoint.
4. Pixel scenes alone cannot settle it (laws 4-7). That is why the report has the layer column
   next to effective scenes.

`bend PROOF.bend --verdict` (rechecked by the proven Lean 4.34.0 kernel): ALL PROOFS CHECK.
