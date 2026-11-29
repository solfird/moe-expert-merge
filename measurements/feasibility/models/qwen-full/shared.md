# Shared-component check of A0.30: Qwen full

Exploratory (A0.30). It supports no claim of section 1 of the protocol and uses no validation or test item.

- Layers: 40 MoE layers of 256 experts, top-8, 32,640 pairs per layer, 2,048 probe tokens per layer; weights: full precision (vendor bf16).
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

## Centered pairs, pooled over the 40 layers (1,305,600 pairs)

| pairs on | tokens | pairs | max | p99 | p99.9 | at or above 0.1 | at or above 0.2 | at or above 0.5 |
|---|---|---|---|---|---|---|---|---|
| raw outputs | all probe tokens | 1,305,600 | 0.5212 | 0.0543 | 0.1676 | 5,547 (0.4249%) | 599 (0.0459%) | 1 (0.0001%) |
| centered outputs | all probe tokens | 1,305,600 | 0.4857 | 0.0186 | 0.0900 | 915 (0.0701%) | 56 (0.0043%) | 0 (0.0000%) |
| centered outputs | co-selected tokens (14,919 eligible pairs, shares of all pairs) | 1,305,600 | 0.5561 | 0.1898 | 0.3481 | 714 (0.0547%) | 130 (0.0100%) | 7 (0.0005%) |

Centered pairs at or above 0.5: 0 on all probe tokens, in 0 layers; 7 on the co-selected tokens.

### The ten highest centered pairs, pooled, on all probe tokens

- layer 39, pair 1: experts (62, 116), cosine 0.4857, probe tokens with both selected 22; expert 62 frequency rank 18 (2273 selections), REAP kept at 50%; expert 116 frequency rank 90 (1193 selections), REAP kept at 50%
- layer 39, pair 2: experts (13, 116), cosine 0.3883, probe tokens with both selected 41; expert 13 frequency rank 11 (2522 selections), REAP kept at 50%; expert 116 frequency rank 90 (1193 selections), REAP kept at 50%
- layer 39, pair 3: experts (116, 130), cosine 0.3603, probe tokens with both selected 13; expert 116 frequency rank 90 (1193 selections), REAP kept at 50%; expert 130 frequency rank 201 (285 selections), REAP kept at 50%
- layer 39, pair 4: experts (13, 62), cosine 0.3509, probe tokens with both selected 103; expert 13 frequency rank 11 (2522 selections), REAP kept at 50%; expert 62 frequency rank 18 (2273 selections), REAP kept at 50%
- layer 39, pair 5: experts (92, 116), cosine 0.3462, probe tokens with both selected 1; expert 92 frequency rank 8 (2694 selections), REAP kept at 50%; expert 116 frequency rank 90 (1193 selections), REAP kept at 50%
- layer 39, pair 6: experts (116, 145), cosine 0.3407, probe tokens with both selected 16; expert 116 frequency rank 90 (1193 selections), REAP kept at 50%; expert 145 frequency rank 39 (1702 selections), REAP kept at 50%
- layer 39, pair 7: experts (62, 92), cosine 0.3398, probe tokens with both selected 1; expert 62 frequency rank 18 (2273 selections), REAP kept at 50%; expert 92 frequency rank 8 (2694 selections), REAP kept at 50%
- layer 39, pair 8: experts (13, 145), cosine 0.3357, probe tokens with both selected 4; expert 13 frequency rank 11 (2522 selections), REAP kept at 50%; expert 145 frequency rank 39 (1702 selections), REAP kept at 50%
- layer 39, pair 9: experts (62, 145), cosine 0.3269, probe tokens with both selected 41; expert 62 frequency rank 18 (2273 selections), REAP kept at 50%; expert 145 frequency rank 39 (1702 selections), REAP kept at 50%
- layer 39, pair 10: experts (30, 116), cosine 0.3248, probe tokens with both selected 63; expert 30 frequency rank 41 (1625 selections), REAP kept at 50%; expert 116 frequency rank 90 (1193 selections), REAP kept at 50%

## Cosine of each expert's output with the mean output

Over all 10,240 experts of all layers: q05 0.043, q25 0.063, q50 0.081, q75 0.098, q95 0.141, mean 0.086. Each cell below is the mean over the layers of the row of a per-layer statistic of the distribution over the experts.

| layers | q05 | q50 | q95 | mean |
|---|---|---|---|---|
| first 8 (layers 0 to 7) | 0.048 | 0.073 | 0.109 | 0.075 |
| middle (layers 8 to 31) | 0.042 | 0.082 | 0.115 | 0.080 |
| last 8 (layers 32 to 39) | 0.047 | 0.116 | 0.176 | 0.114 |
| all 40 layers | 0.044 | 0.087 | 0.126 | 0.086 |

## Norm share of the mean output

| layers | mean norm share | smallest layer | largest layer |
|---|---|---|---|
| first 8 (layers 0 to 7) | 0.006 | 0.005 | 0.008 |
| middle (layers 8 to 31) | 0.007 | 0.005 | 0.015 |
| last 8 (layers 32 to 39) | 0.013 | 0.006 | 0.040 |
| all 40 layers | 0.008 | 0.005 | 0.040 |

Over all layers: mean 0.008, smallest 0.005, largest 0.040.

No reading is fixed for the cosine with the mean output and for the norm share (A0.30). The reading convention of A0.28 on the centered pairs is applied in the summary.

## Per layer

- layer 0: centered pairs max 0.1965, at or above 0.1: 5, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.086; norm share 0.008
- layer 1: centered pairs max 0.0446, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.077; norm share 0.007
- layer 2: centered pairs max 0.0510, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.072; norm share 0.005
- layer 3: centered pairs max 0.0294, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.069; norm share 0.005
- layer 4: centered pairs max 0.0610, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.073; norm share 0.006
- layer 5: centered pairs max 0.0390, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.072; norm share 0.005
- layer 6: centered pairs max 0.0558, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.074; norm share 0.006
- layer 7: centered pairs max 0.0289, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.078; norm share 0.006
- layer 8: centered pairs max 0.0485, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.091; norm share 0.009
- layer 9: centered pairs max 0.0369, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.082; norm share 0.007
- layer 10: centered pairs max 0.0577, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.075; norm share 0.006
- layer 11: centered pairs max 0.0672, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.074; norm share 0.006
- layer 12: centered pairs max 0.0403, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.080; norm share 0.007
- layer 13: centered pairs max 0.0628, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.085; norm share 0.008
- layer 14: centered pairs max 0.0479, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.087; norm share 0.008
- layer 15: centered pairs max 0.0458, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.081; norm share 0.007
- layer 16: centered pairs max 0.0467, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.074; norm share 0.006
- layer 17: centered pairs max 0.0353, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.074; norm share 0.006
- layer 18: centered pairs max 0.0480, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.081; norm share 0.007
- layer 19: centered pairs max 0.0848, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.077; norm share 0.006
- layer 20: centered pairs max 0.0596, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.117; norm share 0.015
- layer 21: centered pairs max 0.0510, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.090; norm share 0.008
- layer 22: centered pairs max 0.0957, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.075; norm share 0.006
- layer 23: centered pairs max 0.1263, at or above 0.1: 1, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.071; norm share 0.006
- layer 24: centered pairs max 0.0434, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.074; norm share 0.006
- layer 25: centered pairs max 0.0736, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.074; norm share 0.006
- layer 26: centered pairs max 0.0659, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.078; norm share 0.007
- layer 27: centered pairs max 0.0319, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.075; norm share 0.006
- layer 28: centered pairs max 0.0409, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.070; norm share 0.005
- layer 29: centered pairs max 0.0611, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.070; norm share 0.005
- layer 30: centered pairs max 0.0492, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.082; norm share 0.007
- layer 31: centered pairs max 0.0601, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.083; norm share 0.007
- layer 32: centered pairs max 0.1402, at or above 0.1: 7, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.076; norm share 0.006
- layer 33: centered pairs max 0.1663, at or above 0.1: 7, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.093; norm share 0.008
- layer 34: centered pairs max 0.1218, at or above 0.1: 3, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.115; norm share 0.013
- layer 35: centered pairs max 0.0431, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.088; norm share 0.008
- layer 36: centered pairs max 0.0460, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.083; norm share 0.007
- layer 37: centered pairs max 0.0676, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.094; norm share 0.008
- layer 38: centered pairs max 0.0874, at or above 0.1: 0, 0.2: 0, 0.5: 0; mean cosine with the mean output 0.129; norm share 0.014
- layer 39: centered pairs max 0.4857, at or above 0.1: 892, 0.2: 56, 0.5: 0; mean cosine with the mean output 0.233; norm share 0.040
