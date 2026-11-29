# Shared-component check of A0.30: nemotron

Exploratory (A0.30). It supports no claim of section 1 of the protocol and uses no validation or test item.

- Layers: 23 MoE layers of 128 experts, top-6, 8,128 pairs per layer, 2,048 probe tokens per layer; weights: dequantized 4-bit.
- Commit: 1c094b4b66d32b8322c8160411f963ba6ea0b96f (with uncommitted changes).
- Choices to be recorded by the author:
  - the share of (3) counts the mean output E times (the part of the summed squared norm that the mean direction accounts for); the mean output counted once would not be a share
  - a layer whose outputs all have norm zero has a norm share of 0
  - the centering uses every expert of the layer, selected or not
  - the probe tokens, the expert inputs, the selection of the co-selected variant and the REAP flags of the top pairs are those of the raw pair counts (A0.28 Tier 2 (a), A0.26 step 1)

## Definitions

- Centered pairs (A0.30 1): for each probe token, the output of every expert of the layer minus the mean output over all experts of the layer; then the pair counts of A0.26 step 1 on those centered outputs: the cosine of the centered outputs of two experts, averaged over the probe tokens (and over the tokens where both are selected), counts at or above 0.1, 0.2 and 0.5.
- Cosine of each expert's output with the mean output (A0.30 2): per expert of a layer, the mean over the probe tokens of the cosine between its output and the mean output over all experts of the layer, 0 on a token where either is the zero vector, shown as a distribution over the experts of the layer.
- Norm share of the mean output (A0.30 3): per layer, E times the sum over the probe tokens of the squared norm of the mean output, divided by the sum over the probe tokens and the experts of the squared norm of the outputs. The centered outputs add up to zero, so this is the part of the summed squared norm that the mean output accounts for.

## Centered pairs, pooled over the 23 layers (186,944 pairs)

| pairs on | tokens | pairs | max | p99 | p99.9 | at or above 0.1 | at or above 0.2 | at or above 0.5 |
|---|---|---|---|---|---|---|---|---|
| raw outputs | all probe tokens | 186,944 | 0.1649 | 0.0449 | 0.0625 | 11 (0.0059%) | 0 (0.0000%) | 0 (0.0000%) |
| centered outputs | all probe tokens | 186,944 | 0.2738 | 0.0969 | 0.1446 | 1,630 (0.8719%) | 8 (0.0043%) | 0 (0.0000%) |
| centered outputs | co-selected tokens (2,384 eligible pairs, shares of all pairs) | 186,944 | 0.4592 | 0.2703 | 0.3934 | 247 (0.1321%) | 46 (0.0246%) | 0 (0.0000%) |

Centered pairs at or above 0.5: 0 on all probe tokens, in 0 layers; 0 on the co-selected tokens.

### The ten highest centered pairs, pooled, on all probe tokens

- layer 3, pair 1: experts (63, 66), cosine 0.2738, probe tokens with both selected 21; expert 63 frequency rank 95 (1143 selections), REAP removed at 50%; expert 66 frequency rank 12 (1862 selections), REAP removed at 50%
- layer 3, pair 2: experts (63, 96), cosine 0.2694, probe tokens with both selected 6; expert 63 frequency rank 95 (1143 selections), REAP removed at 50%; expert 96 frequency rank 53 (1417 selections), REAP removed at 50%
- layer 3, pair 3: experts (66, 96), cosine 0.2228, probe tokens with both selected 13; expert 66 frequency rank 12 (1862 selections), REAP removed at 50%; expert 96 frequency rank 53 (1417 selections), REAP removed at 50%
- layer 1, pair 4: experts (66, 104), cosine 0.2185, probe tokens with both selected 1; expert 66 frequency rank 125 (862 selections), REAP removed at 50%; expert 104 frequency rank 59 (1376 selections), REAP removed at 50%
- layer 3, pair 5: experts (23, 63), cosine 0.2111, probe tokens with both selected 3; expert 23 frequency rank 128 (649 selections), REAP removed at 50%; expert 63 frequency rank 95 (1143 selections), REAP removed at 50%
- layer 1, pair 6: experts (68, 104), cosine 0.2084, probe tokens with both selected 9; expert 68 frequency rank 25 (1625 selections), REAP removed at 50%; expert 104 frequency rank 59 (1376 selections), REAP removed at 50%
- layer 10, pair 7: experts (67, 123), cosine 0.2051, probe tokens with both selected 9; expert 67 frequency rank 94 (1040 selections), REAP removed at 50%; expert 123 frequency rank 87 (1164 selections), REAP removed at 50%
- layer 10, pair 8: experts (67, 84), cosine 0.2040, probe tokens with both selected 7; expert 67 frequency rank 94 (1040 selections), REAP removed at 50%; expert 84 frequency rank 62 (1387 selections), REAP removed at 50%
- layer 1, pair 9: experts (22, 104), cosine 0.1992, probe tokens with both selected 4; expert 22 frequency rank 9 (1919 selections), REAP removed at 50%; expert 104 frequency rank 59 (1376 selections), REAP removed at 50%
- layer 1, pair 10: experts (37, 104), cosine 0.1974, probe tokens with both selected 9; expert 37 frequency rank 42 (1476 selections), REAP kept at 50%; expert 104 frequency rank 59 (1376 selections), REAP removed at 50%

## Cosine of each expert's output with the mean output

Over all 2,944 experts of all layers: q05 0.078, q25 0.103, q50 0.132, q75 0.160, q95 0.194, mean 0.133. Each cell below is the mean over the layers of the row of a per-layer statistic of the distribution over the experts.

| layers | q05 | q50 | q95 | mean |
|---|---|---|---|---|
| first 8 (layers 1 to 17) | 0.117 | 0.154 | 0.190 | 0.153 |
| middle (layers 20 to 34) | 0.116 | 0.149 | 0.189 | 0.150 |
| last 8 (layers 36 to 51) | 0.073 | 0.096 | 0.133 | 0.099 |
| all 23 layers | 0.102 | 0.132 | 0.170 | 0.133 |

## Norm share of the mean output

| layers | mean norm share | smallest layer | largest layer |
|---|---|---|---|
| first 8 (layers 1 to 17) | 0.027 | 0.021 | 0.033 |
| middle (layers 20 to 34) | 0.025 | 0.015 | 0.032 |
| last 8 (layers 36 to 51) | 0.013 | 0.012 | 0.016 |
| all 23 layers | 0.022 | 0.012 | 0.033 |

Over all layers: mean 0.022, smallest 0.012, largest 0.033.

No reading is fixed for the cosine with the mean output and for the norm share (A0.30). The reading convention of A0.28 on the centered pairs is applied in the summary.

## Per layer

- layer 1: centered pairs max 0.2185, at or above 0.1: 860, 0.2: 2, 0.5: 0; mean cosine with the mean output 0.150; norm share 0.033
- layer 3: centered pairs max 0.2738, at or above 0.1: 90, 0.2: 4, 0.5: 0; mean cosine with the mean output 0.180; norm share 0.030
- layer 6: centered pairs max 0.1603, at or above 0.1: 64, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.152; norm share 0.028
- layer 8: centered pairs max 0.1748, at or above 0.1: 84, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.134; norm share 0.022
- layer 10: centered pairs max 0.2051, at or above 0.1: 274, 0.2: 2, 0.5: 0; mean cosine with the mean output 0.139; norm share 0.021
- layer 13: centered pairs max 0.1209, at or above 0.1: 18, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.156; norm share 0.029
- layer 15: centered pairs max 0.1091, at or above 0.1: 6, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.151; norm share 0.025
- layer 17: centered pairs max 0.1461, at or above 0.1: 49, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.163; norm share 0.029
- layer 20: centered pairs max 0.0971, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.170; norm share 0.032
- layer 22: centered pairs max 0.1413, at or above 0.1: 4, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.171; norm share 0.031
- layer 24: centered pairs max 0.1183, at or above 0.1: 7, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.152; norm share 0.026
- layer 27: centered pairs max 0.1220, at or above 0.1: 3, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.157; norm share 0.027
- layer 29: centered pairs max 0.1219, at or above 0.1: 11, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.161; norm share 0.027
- layer 31: centered pairs max 0.0911, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.133; norm share 0.020
- layer 34: centered pairs max 0.0622, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.109; norm share 0.015
- layer 36: centered pairs max 0.0817, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.105; norm share 0.014
- layer 38: centered pairs max 0.0998, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.102; norm share 0.014
- layer 40: centered pairs max 0.1440, at or above 0.1: 53, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.092; norm share 0.012
- layer 43: centered pairs max 0.1449, at or above 0.1: 24, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.092; norm share 0.012
- layer 45: centered pairs max 0.1194, at or above 0.1: 8, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.091; norm share 0.013
- layer 47: centered pairs max 0.1375, at or above 0.1: 67, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.095; norm share 0.014
- layer 49: centered pairs max 0.1163, at or above 0.1: 3, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.104; norm share 0.015
- layer 51: centered pairs max 0.1437, at or above 0.1: 5, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.109; norm share 0.016
