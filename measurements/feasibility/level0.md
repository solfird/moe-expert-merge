# Feasibility look, Level 0: weights only (H3 diagnostic of A0.9)

Exploratory (A0.17). It supports no claim of section 1 of the protocol and uses no validation or test item.

- Layers: 40 MoE layers of 256 experts, 32,640 expert pairs per layer.
- Reference expert of the alignment: 0.
- Commit: 9b1db1b17cf011de9fc6efbbf157207f5d388395 (clean).
- Deviations from the protocol text, to be recorded by the author:
  - (c) uses weight-matched alignment, not the probe alignment of A0.3: Level 0 has no probe, so hidden units are matched by Hungarian assignment on the Pearson correlation of their input weights
  - (b) is computed over all pairs of experts (32,640 per layer), as A0.9 says, not over a sample

## Definitions

- Every distribution is shown as its 5th, 25th, 50th, 75th and 95th percentiles (linear interpolation between order statistics) and its mean.
- Difference ratio (A0.9 a): for one expert of a layer, the norm of its weights minus the mean of the layer's experts, divided by the norm of its own weights, with norms taken over all entries of gate_up_proj, of down_proj, or of both together, in float32.
- Sign agreement (A0.9 b): for two experts of a layer, the share of weight entries where their two differences from the layer mean have the same sign, over all pairs of experts of the layer and over the entries of gate_up_proj, of down_proj, or of both; an entry where both differences are exactly zero counts as agreement and an entry where only one of them is zero counts as disagreement.
- Weight cosine: the cosine between the flattened weights of two experts of a layer, over all pairs of experts of the layer and over the entries of gate_up_proj, of down_proj, or of both.
- Mean-expert ratio: the norm of the layer's mean expert divided by the mean of the norms of the layer's experts, where a value far below 1 means that the experts cancel in the mean.
- Weight-matched alignment (not the probe alignment of A0.3): the hidden units of each expert are permuted by the Hungarian assignment that maximizes the summed Pearson correlation, between those units and the units of the reference expert, of the unit's input weights (its gate row followed by its up row, 2 x hidden size entries), after which the difference ratio, the sign agreement and the weight cosine are recomputed with the mean taken over the permuted experts.
- Matched correlation: for one expert, the mean over its hidden units of the Pearson correlation between a unit and the reference-expert unit it is paired with, before matching (unit u with unit u) and after matching.

Each cell of the two tables is the mean, over the layers of the row, of the per-layer median (q50) of the statistic, to three decimals; the last two rows give the smallest and the largest per-layer median.

## Raw weights

| layers | difference ratio gate_up | difference ratio down | difference ratio both | sign agreement gate_up | sign agreement down | sign agreement both | weight cosine both | mean-expert ratio both |
|---|---|---|---|---|---|---|---|---|
| first 8 (layers 0 to 7) | 0.997 | 0.998 | 0.998 | 0.509 | 0.509 | 0.509 | 0.001 | 0.070 |
| middle (layers 8 to 31) | 0.997 | 0.998 | 0.997 | 0.499 | 0.499 | 0.499 | 0.001 | 0.074 |
| last 8 (layers 32 to 39) | 0.995 | 0.998 | 0.996 | 0.499 | 0.499 | 0.499 | 0.004 | 0.089 |
| all 40 layers | 0.997 | 0.998 | 0.997 | 0.501 | 0.501 | 0.501 | 0.002 | 0.076 |
| smallest over layers | 0.994 | 0.998 | 0.995 | 0.499 | 0.499 | 0.499 | 0.000 | 0.067 |
| largest over layers | 0.998 | 0.998 | 0.998 | 0.579 | 0.579 | 0.579 | 0.005 | 0.097 |

## After weight-matched alignment

| layers | difference ratio gate_up | difference ratio down | difference ratio both | sign agreement gate_up | sign agreement down | sign agreement both | weight cosine both | mean-expert ratio both | matched correlation before | matched correlation after |
|---|---|---|---|---|---|---|---|---|---|---|
| first 8 (layers 0 to 7) | 0.996 | 0.998 | 0.997 | 0.517 | 0.517 | 0.517 | 0.003 | 0.083 | 0.002 | 0.046 |
| middle (layers 8 to 31) | 0.996 | 0.998 | 0.996 | 0.499 | 0.499 | 0.499 | 0.003 | 0.088 | 0.002 | 0.049 |
| last 8 (layers 32 to 39) | 0.994 | 0.998 | 0.995 | 0.499 | 0.499 | 0.499 | 0.006 | 0.101 | 0.005 | 0.053 |
| all 40 layers | 0.995 | 0.998 | 0.996 | 0.502 | 0.502 | 0.502 | 0.004 | 0.090 | 0.003 | 0.049 |
| smallest over layers | 0.993 | 0.998 | 0.994 | 0.499 | 0.499 | 0.499 | 0.002 | 0.080 | 0.000 | 0.026 |
| largest over layers | 0.996 | 0.998 | 0.997 | 0.645 | 0.645 | 0.645 | 0.007 | 0.111 | 0.010 | 0.061 |

## Spread within a layer

Mean over all layers of the 5th, 50th and 95th percentile over the experts (difference ratio) or over the pairs of experts (sign agreement, weight cosine), both tensors together.

| statistic | raw q05 | raw q50 | raw q95 | aligned q05 | aligned q50 | aligned q95 |
|---|---|---|---|---|---|---|
| difference ratio, both tensors | 0.996 | 0.997 | 0.998 | 0.995 | 0.996 | 0.998 |
| sign agreement, both tensors | 0.498 | 0.501 | 0.503 | 0.498 | 0.502 | 0.506 |
| weight cosine, both tensors | 0.000 | 0.002 | 0.004 | 0.002 | 0.004 | 0.007 |
