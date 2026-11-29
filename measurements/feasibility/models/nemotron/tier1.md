# Feasibility look, A0.28 Tier 1: weights only, nemotron

Exploratory (A0.28). It supports no claim of section 1 of the protocol and uses no validation or test item. The weights are the dequantized 4-bit weights (the full-precision files are not on disk).

- Model: `mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit`, snapshot `55ac8c89261109b36c04371cd3f479a4594208c8`.
- Layers: 23 MoE layers of 128 experts, 8,128 expert pairs per layer (layers 1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51).
- Commit: 1c094b4b66d32b8322c8160411f963ba6ea0b96f (with uncommitted changes).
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
- Columns of this model: `fc1` is fc1 (the up projection; the expert has no gate projection) (`fc1`); `fc2` is fc2 (the down projection) (`fc2`); `both` is every tensor. Where the sentences above say `gate_up_proj` and `down_proj`, read the first and the second column.

Each cell of the first table is the mean, over the layers of the row, of the per-layer median (q50) of the statistic, to three decimals; the last two rows give the smallest and the largest per-layer median.

## Raw weights

| layers | difference ratio fc1 | difference ratio fc2 | difference ratio both | sign agreement fc1 | sign agreement fc2 | sign agreement both | weight cosine both | mean-expert ratio both |
|---|---|---|---|---|---|---|---|---|
| first 8 (layers 1 to 17) | 0.979 | 0.995 | 0.987 | 0.501 | 0.501 | 0.501 | 0.017 | 0.158 |
| middle (layers 20 to 34) | 0.988 | 0.996 | 0.992 | 0.500 | 0.501 | 0.500 | 0.009 | 0.130 |
| last 8 (layers 36 to 51) | 0.985 | 0.996 | 0.991 | 0.500 | 0.501 | 0.500 | 0.011 | 0.138 |
| all 23 layers | 0.984 | 0.996 | 0.990 | 0.500 | 0.501 | 0.500 | 0.013 | 0.143 |
| smallest over layers | 0.967 | 0.994 | 0.981 | 0.499 | 0.500 | 0.500 | 0.004 | 0.109 |
| largest over layers | 0.993 | 0.996 | 0.994 | 0.513 | 0.502 | 0.507 | 0.029 | 0.195 |

## Spread within a layer

Mean over all layers of the 5th, 50th and 95th percentile over the experts (difference ratio) or over the pairs of experts (sign agreement, weight cosine), all tensors together.

| statistic | q05 | q50 | q95 |
|---|---|---|---|
| difference ratio, both | 0.987 | 0.990 | 0.992 |
| sign agreement, both | 0.500 | 0.500 | 0.501 |
| weight cosine, both | 0.010 | 0.013 | 0.017 |

Experts per layer 128; the table above is the whole of Tier 1.
