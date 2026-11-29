# Feasibility look, A0.28 Tier 1: weights only, gemma4

Exploratory (A0.28). It supports no claim of section 1 of the protocol and uses no validation or test item. The weights are the dequantized 4-bit weights (the full-precision files are not on disk).

- Model: `mlx-community/gemma-4-26b-a4b-it-4bit`, snapshot `0d77464eeb233a2da68ebf9d7dc4edaac7db956d`.
- Layers: 30 MoE layers of 128 experts, 8,128 expert pairs per layer (layers 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29).
- Commit: 89d3bc72364268865b5e1fabf27bc4a2951ac9a6 (with uncommitted changes).
- Choices and deviations to be recorded by the author:
  - the weights are the dequantized 4-bit weights; the full-precision files of these models are not on disk (A0.28)
  - (b) is computed over all pairs of experts (8,128 per layer), as A0.9 says, not over a sample
  - the weight-matched alignment of Level 0 is not computed: A0.28 lists the four raw measures only
  - an entry where both differences from the mean are exactly zero counts as sign agreement
  - percentiles by linear interpolation

## Definitions

- Every distribution is shown as its 5th, 25th, 50th, 75th and 95th percentiles (linear interpolation between order statistics) and its mean.
- Difference ratio (A0.9 a): for one expert of a layer, the norm of its weights minus the mean of the layer's experts, divided by the norm of its own weights, with norms taken over all entries of gate_up_proj, of down_proj, or of both together, in float32.
- Sign agreement (A0.9 b): for two experts of a layer, the share of weight entries where their two differences from the layer mean have the same sign, over all pairs of experts of the layer and over the entries of gate_up_proj, of down_proj, or of both; an entry where both differences are exactly zero counts as agreement and an entry where only one of them is zero counts as disagreement.
- Weight cosine: the cosine between the flattened weights of two experts of a layer, over all pairs of experts of the layer and over the entries of gate_up_proj, of down_proj, or of both.
- Mean-expert ratio: the norm of the layer's mean expert divided by the mean of the norms of the layer's experts, where a value far below 1 means that the experts cancel in the mean.
- Columns of this model: `gate_up` is gate_proj and up_proj together (the vendor's gate_up_proj) (`gate_proj`, `up_proj`); `down` is down_proj (`down_proj`); `both` is every tensor. Where the sentences above say `gate_up_proj` and `down_proj`, read the first and the second column.

Each cell of the first table is the mean, over the layers of the row, of the per-layer median (q50) of the statistic, to three decimals; the last two rows give the smallest and the largest per-layer median.

## Raw weights

| layers | difference ratio gate_up | difference ratio down | difference ratio both | sign agreement gate_up | sign agreement down | sign agreement both | weight cosine both | mean-expert ratio both |
|---|---|---|---|---|---|---|---|---|
| first 8 (layers 0 to 7) | 0.992 | 0.996 | 0.994 | 0.501 | 0.501 | 0.501 | 0.003 | 0.107 |
| middle (layers 8 to 21) | 0.994 | 0.996 | 0.995 | 0.501 | 0.501 | 0.501 | 0.002 | 0.101 |
| last 8 (layers 22 to 29) | 0.994 | 0.996 | 0.995 | 0.500 | 0.501 | 0.501 | 0.002 | 0.099 |
| all 30 layers | 0.993 | 0.996 | 0.995 | 0.501 | 0.501 | 0.501 | 0.002 | 0.102 |
| smallest over layers | 0.989 | 0.996 | 0.993 | 0.500 | 0.501 | 0.500 | 0.000 | 0.091 |
| largest over layers | 0.996 | 0.996 | 0.996 | 0.501 | 0.501 | 0.501 | 0.006 | 0.121 |

## Spread within a layer

Mean over all layers of the 5th, 50th and 95th percentile over the experts (difference ratio) or over the pairs of experts (sign agreement, weight cosine), all tensors together.

| statistic | q05 | q50 | q95 |
|---|---|---|---|
| difference ratio, both | 0.993 | 0.995 | 0.996 |
| sign agreement, both | 0.500 | 0.501 | 0.501 |
| weight cosine, both | 0.001 | 0.002 | 0.005 |

Experts per layer 128; the table above is the whole of Tier 1.
