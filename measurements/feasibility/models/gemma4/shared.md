# Shared-component check of A0.30: gemma4

Exploratory (A0.30). It supports no claim of section 1 of the protocol and uses no validation or test item.

- Layers: 30 MoE layers of 128 experts, top-8, 8,128 pairs per layer, 2,048 probe tokens per layer; weights: dequantized 4-bit.
- Commit: ee5660c159da5159cb81d1aae1b709fa8fcc8795 (with uncommitted changes).
- Choices to be recorded by the author:
  - the share of (3) counts the mean output E times (the part of the summed squared norm that the mean direction accounts for); the mean output counted once would not be a share
  - a layer whose outputs all have norm zero has a norm share of 0
  - the centering uses every expert of the layer, selected or not
  - the probe tokens, the expert inputs, the selection of the co-selected variant and the REAP flags of the top pairs are those of the raw pair counts (A0.28 Tier 2 (a), A0.26 step 1)

## Definitions

- Centered pairs (A0.30 1): for each probe token, the output of every expert of the layer minus the mean output over all experts of the layer; then the pair counts of A0.26 step 1 on those centered outputs: the cosine of the centered outputs of two experts, averaged over the probe tokens (and over the tokens where both are selected), counts at or above 0.1, 0.2 and 0.5.
- Cosine of each expert's output with the mean output (A0.30 2): per expert of a layer, the mean over the probe tokens of the cosine between its output and the mean output over all experts of the layer, 0 on a token where either is the zero vector, shown as a distribution over the experts of the layer.
- Norm share of the mean output (A0.30 3): per layer, E times the sum over the probe tokens of the squared norm of the mean output, divided by the sum over the probe tokens and the experts of the squared norm of the outputs. The centered outputs add up to zero, so this is the part of the summed squared norm that the mean output accounts for.

## Centered pairs, pooled over the 30 layers (243,840 pairs)

| pairs on | tokens | pairs | max | p99 | p99.9 | at or above 0.1 | at or above 0.2 | at or above 0.5 |
|---|---|---|---|---|---|---|---|---|
| raw outputs | all probe tokens | 243,840 | 0.5555 | 0.3913 | 0.4665 | 165,697 (67.9532%) | 66,400 (27.2310%) | 61 (0.0250%) |
| centered outputs | all probe tokens | 243,840 | 0.5748 | 0.0743 | 0.2479 | 1,321 (0.5417%) | 404 (0.1657%) | 39 (0.0160%) |
| centered outputs | co-selected tokens (22,653 eligible pairs, shares of all pairs) | 243,840 | 0.9804 | 0.2870 | 0.8468 | 1,125 (0.4614%) | 375 (0.1538%) | 120 (0.0492%) |

Centered pairs at or above 0.5: 39 on all probe tokens, in 2 layers; 120 on the co-selected tokens.

### The ten highest centered pairs, pooled, on all probe tokens

- layer 4, pair 1: experts (1, 27), cosine 0.5748, probe tokens with both selected 987; expert 1 frequency rank 6 (14924 selections), REAP removed at 50%; expert 27 frequency rank 5 (15677 selections), REAP removed at 50%
- layer 4, pair 2: experts (77, 107), cosine 0.5720, probe tokens with both selected 68; expert 77 frequency rank 11 (4516 selections), REAP removed at 50%; expert 107 frequency rank 14 (2936 selections), REAP removed at 50%
- layer 4, pair 3: experts (55, 119), cosine 0.5713, probe tokens with both selected 1241; expert 55 frequency rank 3 (18400 selections), REAP removed at 50%; expert 119 frequency rank 1 (19042 selections), REAP removed at 50%
- layer 4, pair 4: experts (23, 119), cosine 0.5674, probe tokens with both selected 1260; expert 23 frequency rank 2 (18626 selections), REAP removed at 50%; expert 119 frequency rank 1 (19042 selections), REAP removed at 50%
- layer 4, pair 5: experts (23, 55), cosine 0.5591, probe tokens with both selected 1244; expert 23 frequency rank 2 (18626 selections), REAP removed at 50%; expert 55 frequency rank 3 (18400 selections), REAP removed at 50%
- layer 4, pair 6: experts (27, 77), cosine 0.5542, probe tokens with both selected 297; expert 27 frequency rank 5 (15677 selections), REAP removed at 50%; expert 77 frequency rank 11 (4516 selections), REAP removed at 50%
- layer 4, pair 7: experts (1, 119), cosine 0.5523, probe tokens with both selected 1034; expert 1 frequency rank 6 (14924 selections), REAP removed at 50%; expert 119 frequency rank 1 (19042 selections), REAP removed at 50%
- layer 4, pair 8: experts (27, 119), cosine 0.5498, probe tokens with both selected 1076; expert 27 frequency rank 5 (15677 selections), REAP removed at 50%; expert 119 frequency rank 1 (19042 selections), REAP removed at 50%
- layer 4, pair 9: experts (27, 47), cosine 0.5480, probe tokens with both selected 447; expert 27 frequency rank 5 (15677 selections), REAP removed at 50%; expert 47 frequency rank 8 (6473 selections), REAP removed at 50%
- layer 4, pair 10: experts (27, 107), cosine 0.5468, probe tokens with both selected 219; expert 27 frequency rank 5 (15677 selections), REAP removed at 50%; expert 107 frequency rank 14 (2936 selections), REAP removed at 50%

## Cosine of each expert's output with the mean output

Over all 3,840 experts of all layers: q05 0.145, q25 0.284, q50 0.383, q75 0.473, q95 0.588, mean 0.377. Each cell below is the mean over the layers of the row of a per-layer statistic of the distribution over the experts.

| layers | q05 | q50 | q95 | mean |
|---|---|---|---|---|
| first 8 (layers 0 to 7) | 0.223 | 0.395 | 0.507 | 0.385 |
| middle (layers 8 to 21) | 0.245 | 0.419 | 0.562 | 0.412 |
| last 8 (layers 22 to 29) | 0.151 | 0.317 | 0.441 | 0.309 |
| all 30 layers | 0.214 | 0.386 | 0.515 | 0.377 |

## Norm share of the mean output

| layers | mean norm share | smallest layer | largest layer |
|---|---|---|---|
| first 8 (layers 0 to 7) | 0.096 | 0.018 | 0.152 |
| middle (layers 8 to 21) | 0.145 | 0.080 | 0.199 |
| last 8 (layers 22 to 29) | 0.102 | 0.030 | 0.168 |
| all 30 layers | 0.120 | 0.018 | 0.199 |

Over all layers: mean 0.120, smallest 0.018, largest 0.199.

No reading is fixed for the cosine with the mean output and for the norm share (A0.30). The reading convention of A0.28 on the centered pairs is applied in the summary.

## Per layer

- layer 0: centered pairs max 0.3150, at or above 0.1: 98, 0.2: 8, 0.5: 0; mean cosine with the mean output 0.171; norm share 0.018
- layer 1: centered pairs max 0.2393, at or above 0.1: 17, 0.2: 3, 0.5: 0; mean cosine with the mean output 0.237; norm share 0.041
- layer 2: centered pairs max 0.5169, at or above 0.1: 299, 0.2: 60, 0.5: 1; mean cosine with the mean output 0.458; norm share 0.108
- layer 3: centered pairs max 0.1981, at or above 0.1: 45, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.345; norm share 0.059
- layer 4: centered pairs max 0.5748, at or above 0.1: 611, 0.2: 327, 0.5: 38; mean cosine with the mean output 0.565; norm share 0.116
- layer 5: centered pairs max 0.2280, at or above 0.1: 32, 0.2: 1, 0.5: 0; mean cosine with the mean output 0.455; norm share 0.152
- layer 6: centered pairs max 0.2122, at or above 0.1: 10, 0.2: 1, 0.5: 0; mean cosine with the mean output 0.475; norm share 0.149
- layer 7: centered pairs max 0.1504, at or above 0.1: 12, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.372; norm share 0.121
- layer 8: centered pairs max 0.1095, at or above 0.1: 2, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.439; norm share 0.174
- layer 9: centered pairs max 0.1646, at or above 0.1: 61, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.451; norm share 0.199
- layer 10: centered pairs max 0.2409, at or above 0.1: 54, 0.2: 4, 0.5: 0; mean cosine with the mean output 0.525; norm share 0.169
- layer 11: centered pairs max 0.1346, at or above 0.1: 5, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.437; norm share 0.150
- layer 12: centered pairs max 0.1333, at or above 0.1: 4, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.446; norm share 0.131
- layer 13: centered pairs max 0.0840, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.436; norm share 0.153
- layer 14: centered pairs max 0.1625, at or above 0.1: 19, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.436; norm share 0.158
- layer 15: centered pairs max 0.0964, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.329; norm share 0.133
- layer 16: centered pairs max 0.1890, at or above 0.1: 18, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.384; norm share 0.197
- layer 17: centered pairs max 0.1159, at or above 0.1: 3, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.387; norm share 0.106
- layer 18: centered pairs max 0.0910, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.341; norm share 0.080
- layer 19: centered pairs max 0.1300, at or above 0.1: 2, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.413; norm share 0.125
- layer 20: centered pairs max 0.1022, at or above 0.1: 1, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.366; norm share 0.118
- layer 21: centered pairs max 0.1056, at or above 0.1: 1, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.381; norm share 0.136
- layer 22: centered pairs max 0.1151, at or above 0.1: 5, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.420; norm share 0.168
- layer 23: centered pairs max 0.1621, at or above 0.1: 19, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.397; norm share 0.161
- layer 24: centered pairs max 0.0972, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.321; norm share 0.099
- layer 25: centered pairs max 0.0977, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.316; norm share 0.109
- layer 26: centered pairs max 0.0801, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.291; norm share 0.081
- layer 27: centered pairs max 0.0915, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.294; norm share 0.100
- layer 28: centered pairs max 0.1019, at or above 0.1: 1, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.253; norm share 0.066
- layer 29: centered pairs max 0.1175, at or above 0.1: 2, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.177; norm share 0.030
