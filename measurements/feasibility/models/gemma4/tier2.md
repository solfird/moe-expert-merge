# Feasibility look, A0.28 Tier 2: one calibration pass, gemma4

Exploratory (A0.28). It supports no claim of section 1 of the protocol and uses no validation or test item.

- Model: `mlx-community/gemma-4-26b-a4b-it-4bit`, snapshot `0d77464eeb233a2da68ebf9d7dc4edaac7db956d`.
- Calibration: 96 prompts of draw D1 ({'code': 32, 'general': 32, 'math': 32}), greedy completions of at most 256 new tokens, 7,904 prompt tokens and 21,122 generated tokens, 68 completions cut by the limit, 0 empty. Ties at the 8-th place: 79058 of 870,780 (layer, token) pairs.
- Layers: 30 MoE layers of 128 experts, top-8, 8,128 pairs per layer, 2,048 probe tokens per layer.
- Commit: 4d346186b29558ac7de1ba8d3c3ac089e7311afa (with uncommitted changes).
- Deviations and choices to be recorded by the author:
  - the weights are the dequantized 4-bit weights; the full-precision files of these models are not on disk (A0.28)
  - a new router row has no gate value: the per-expert scale of a new expert is not defined by A0.28
  - calibration token limit 256, the value of Level 1 (A0.20); A0.28 says 'the same 96 prompts ... greedy completion' and gives no limit
  - the chat template options are those of the harness (`soup_eval.prompts.CHAT_OPTIONS`, thinking off); A0.28 says 'the model's own chat template'
  - the probe of Gemma 4 stores the residual that enters the router (`h`); the input of the experts is computed from it with the norm weight of the layer; the probe of Nemotron stores the state that the mixer reads
  - the gates of the shares of Tier 2 (b) are the gates the model applies (for Gemma 4 the softmax times `per_expert_scale`, for Nemotron the normalized sigmoid scores times the scaling factor); the shares are ratios
  - Tier 2 (b) is reported on all calibration tokens (statistics of the run) and on the probe tokens
  - Tier 1 reports the raw weights only: A0.28 names four measures and no alignment
  - the parity check uses the first 64 probe tokens for the slow reference and all 2,048 probe tokens for the fast routing, on the first, the middle and the last MoE layer, with the tolerance of A0.19 (1e-5 of the largest magnitude)
  - calibration snapshots are written every 8 prompts (it changes no result)
  - A0.29 is applied to (c): a group of removed experts none of whose members a calibration token selected gets no new row, is reported as "no row: members never selected", counts as a new-row share of 0, and keeps the share of its members in the full model; the groups, layers and experts concerned and the experts never selected per layer are reported, at the one rate of (c), 50%, and the never-selected experts the REAP set removes at each rate

## Definitions

- pair_cosine: Pair cosine (A0.9 d, A0.26): the cosine between the outputs of two experts of a layer on the probe, averaged over probe tokens (the A0.3 similarity). The outputs are those of the dequantized 4-bit experts in float32, on the expert input computed from the probe hidden states of the calibration run (the state that enters the router; for Gemma 4 the experts read its normalization).
- coselected_cosine: The same cosine averaged over the probe tokens whose top-k (the gate rule of the model, float32, on the probe hidden states) holds both experts, for the pairs with at least 20 such tokens.
- similar_pair: A pair with a cosine at or above 0.5 (A0.26).
- gate_share: Removed gate share: the sum over tokens of the gates that the model applies to the experts removed at that rate by the REAP kept set, divided by the sum of all applied gates (one set of k per token). Applied gate: the factor the expert output is multiplied by.
- selection_share: Removed selection share: the number of top-k selections of the tokens that go to the removed experts, divided by the number of selections (k times the number of tokens).
- new_row_share: New-row selection share: the share of probe tokens whose top-k, over the kept rows and the new rows, holds the new row, by the ranking score of the gate. Members' share: the share of probe tokens whose top-k in the full model holds at least one member of the group.

## (a) Pairs of experts, pooled over the 30 layers (243,840 pairs)

| tokens | pairs | max | p99 | p99.9 | at or above 0.1 | at or above 0.2 | at or above 0.5 |
|---|---|---|---|---|---|---|---|
| all probe tokens | 243,840 | 0.5555 | 0.3913 | 0.4665 | 165,697 (67.9532%) | 66,400 (27.2310%) | 61 (0.0250%) |
| co-selected tokens (22,653 eligible pairs, shares of all pairs) | 243,840 | 0.6369 | 0.3445 | 0.4578 | 19,419 (7.9638%) | 5,670 (2.3253%) | 8 (0.0033%) |

Pairs at or above 0.5: 61 on all probe tokens, in 2 layers; 8 on the co-selected tokens, in 5 layers. On the co-selected tokens, shares of the eligible pairs: at or above 0.2 25.0298%, at or above 0.5 0.0353%.

### The ten highest pairs, pooled, on all probe tokens

- layer 4, pair 1: experts (7, 14), cosine 0.5555, probe tokens with both selected 9; expert 7 frequency rank 65 (713 selections), REAP kept at 50%; expert 14 frequency rank 70 (624 selections), REAP kept at 50%
- layer 4, pair 2: experts (7, 81), cosine 0.5436, probe tokens with both selected 0; expert 7 frequency rank 65 (713 selections), REAP kept at 50%; expert 81 frequency rank 124 (4 selections), REAP removed at 50%
- layer 4, pair 3: experts (7, 42), cosine 0.5432, probe tokens with both selected 7; expert 7 frequency rank 65 (713 selections), REAP kept at 50%; expert 42 frequency rank 83 (496 selections), REAP kept at 50%
- layer 10, pair 4: experts (8, 103), cosine 0.5384, probe tokens with both selected 1; expert 8 frequency rank 57 (1348 selections), REAP removed at 50%; expert 103 frequency rank 99 (580 selections), REAP removed at 50%
- layer 10, pair 5: experts (71, 103), cosine 0.5350, probe tokens with both selected 0; expert 71 frequency rank 127 (62 selections), REAP removed at 50%; expert 103 frequency rank 99 (580 selections), REAP removed at 50%
- layer 10, pair 6: experts (8, 71), cosine 0.5349, probe tokens with both selected 0; expert 8 frequency rank 57 (1348 selections), REAP removed at 50%; expert 71 frequency rank 127 (62 selections), REAP removed at 50%
- layer 4, pair 7: experts (14, 42), cosine 0.5347, probe tokens with both selected 4; expert 14 frequency rank 70 (624 selections), REAP kept at 50%; expert 42 frequency rank 83 (496 selections), REAP kept at 50%
- layer 10, pair 8: experts (8, 79), cosine 0.5330, probe tokens with both selected 18; expert 8 frequency rank 57 (1348 selections), REAP removed at 50%; expert 79 frequency rank 3 (7500 selections), REAP removed at 50%
- layer 4, pair 9: experts (7, 87), cosine 0.5309, probe tokens with both selected 11; expert 7 frequency rank 65 (713 selections), REAP kept at 50%; expert 87 frequency rank 31 (1418 selections), REAP kept at 50%
- layer 4, pair 10: experts (7, 9), cosine 0.5301, probe tokens with both selected 10; expert 7 frequency rank 65 (713 selections), REAP kept at 50%; expert 9 frequency rank 69 (628 selections), REAP kept at 50%

## (b) Share of the routing that goes to the removed experts (REAP kept set)

Mean over the layers of the row, on all calibration tokens.

| layers | 25%: gate mass | 25%: selections | 50%: gate mass | 50%: selections | 75%: gate mass | 75%: selections |
|---|---|---|---|---|---|---|
| first 8 (layers 0 to 7) | 0.241 | 0.252 | 0.491 | 0.509 | 0.724 | 0.745 |
| middle (layers 8 to 21) | 0.181 | 0.194 | 0.443 | 0.470 | 0.729 | 0.756 |
| last 8 (layers 22 to 29) | 0.106 | 0.128 | 0.347 | 0.382 | 0.673 | 0.701 |
| all 30 layers | 0.177 | 0.192 | 0.431 | 0.457 | 0.712 | 0.738 |

Mean over the layers of the row, on the probe tokens.

| layers | 25%: gate mass | 25%: selections | 50%: gate mass | 50%: selections | 75%: gate mass | 75%: selections |
|---|---|---|---|---|---|---|
| first 8 (layers 0 to 7) | 0.237 | 0.250 | 0.489 | 0.510 | 0.720 | 0.744 |
| middle (layers 8 to 21) | 0.184 | 0.197 | 0.445 | 0.472 | 0.729 | 0.755 |
| last 8 (layers 22 to 29) | 0.108 | 0.131 | 0.351 | 0.384 | 0.673 | 0.702 |
| all 30 layers | 0.178 | 0.193 | 0.431 | 0.459 | 0.712 | 0.738 |

## (c) Selection share of the new router rows at 50% removed

Shares of the probe tokens. S1-avg: one soup of all removed experts, one new row. S4-avg: four soups, four new rows, in the order of their smallest member (a group number means nothing across layers). A mean over layers is a mean of per-layer shares.

| arm | group | groups with no row | new row share (mean) | (layers min to max) | members' share (mean) | mean members in top-k |
|---|---|---|---|---|---|---|
| S1-avg | 0 | 0 of 30 layers | 95.8659% | 71.4844% to 99.9512% | 97.9867% | 3.738 |
| S1-avg | all rows | 0 of 30 groups | 95.8659% | 71.4844% to 99.9512% | 97.9867% | 3.738 |
| S4-avg | 0 | 0 of 30 layers | 89.7575% | 0.7324% to 99.9512% | 92.2770% | 3.660 |
| S4-avg | 1 | 2 of 30 layers | 13.2780% | 0.0000% to 98.3887% | 9.6126% | 0.256 |
| S4-avg | 2 | 3 of 30 layers | 6.0482% | 0.0000% to 48.1445% | 2.6221% | 0.026 |
| S4-avg | 3 | 1 of 30 layers | 6.4242% | 0.0000% to 51.4160% | 2.3812% | 0.024 |
| S4-avg | all rows | 6 of 120 groups | 28.8770% | 0.0000% to 99.9512% | 26.7232% | 0.991 |

A group none of whose members any calibration token selected gets no new row (A0.29): it counts as a new-row share of 0 in the means above, and its members' share in the full model is still reported.

## Groups with no row and experts never selected (A0.29)

- S1-avg at 50% removed: no group without a row.
- S4-avg at 50% removed: 6 groups without a row in 6 layers (2, 4, 19, 20, 21, 22), 6 experts in them.
  - S4-avg, layer 2, group 2: no row: members never selected (1 members)
  - S4-avg, layer 4, group 2: no row: members never selected (1 members)
  - S4-avg, layer 19, group 1: no row: members never selected (1 members)
  - S4-avg, layer 20, group 2: no row: members never selected (1 members)
  - S4-avg, layer 21, group 3: no row: members never selected (1 members)
  - S4-avg, layer 22, group 1: no row: members never selected (1 members)

Experts never selected on the calibration run: 36 in 15 of 30 layers. Per layer (layer: experts): 0: 2, 1: 3, 2: 2, 3: 1, 4: 2, 5: 2, 6: 0, 7: 0, 8: 0, 9: 1, 10: 0, 11: 0, 12: 0, 13: 0, 14: 0, 15: 0, 16: 2, 17: 2, 18: 2, 19: 6, 20: 3, 21: 3, 22: 2, 23: 0, 24: 0, 25: 0, 26: 3, 27: 0, 28: 0, 29: 0.
Of them, the experts that the REAP kept set removes: 25% removed: 36; 50% removed: 36; 75% removed: 36.

## Per layer, all pairs

- layer 0: max 0.3093, p99 0.1426, p99.9 0.2116; at or above 0.1: 400, 0.2: 12, 0.5: 0
- layer 1: max 0.2551, p99 0.1217, p99.9 0.1709; at or above 0.1: 382, 0.2: 6, 0.5: 0
- layer 2: max 0.4181, p99 0.3532, p99.9 0.3830; at or above 0.1: 7294, 0.2: 5060, 0.5: 0
- layer 3: max 0.3078, p99 0.2390, p99.9 0.2757; at or above 0.1: 5245, 0.2: 429, 0.5: 0
- layer 4: max 0.5555, p99 0.4715, p99.9 0.5176; at or above 0.1: 8024, 0.2: 7615, 0.5: 19
- layer 5: max 0.4188, p99 0.3501, p99.9 0.3864; at or above 0.1: 7668, 0.2: 4488, 0.5: 0
- layer 6: max 0.4163, p99 0.3684, p99.9 0.3957; at or above 0.1: 7767, 0.2: 5355, 0.5: 0
- layer 7: max 0.2810, p99 0.2453, p99.9 0.2653; at or above 0.1: 6112, 0.2: 1025, 0.5: 0
- layer 8: max 0.3868, p99 0.3229, p99.9 0.3598; at or above 0.1: 7587, 0.2: 3829, 0.5: 0
- layer 9: max 0.4610, p99 0.3939, p99.9 0.4376; at or above 0.1: 7361, 0.2: 4127, 0.5: 0
- layer 10: max 0.5384, p99 0.4843, p99.9 0.5236; at or above 0.1: 7471, 0.2: 6727, 0.5: 42
- layer 11: max 0.4791, p99 0.3712, p99.9 0.4438; at or above 0.1: 7258, 0.2: 3596, 0.5: 0
- layer 12: max 0.4445, p99 0.3651, p99.9 0.4180; at or above 0.1: 7638, 0.2: 3934, 0.5: 0
- layer 13: max 0.4383, p99 0.3367, p99.9 0.3870; at or above 0.1: 7421, 0.2: 3401, 0.5: 0
- layer 14: max 0.4888, p99 0.3803, p99.9 0.4469; at or above 0.1: 7117, 0.2: 3489, 0.5: 0
- layer 15: max 0.3504, p99 0.2434, p99.9 0.3170; at or above 0.1: 3985, 0.2: 341, 0.5: 0
- layer 16: max 0.4538, p99 0.2996, p99.9 0.3554; at or above 0.1: 6192, 0.2: 1337, 0.5: 0
- layer 17: max 0.4182, p99 0.3111, p99.9 0.3613; at or above 0.1: 6148, 0.2: 1764, 0.5: 0
- layer 18: max 0.3028, p99 0.2344, p99.9 0.2727; at or above 0.1: 4837, 0.2: 366, 0.5: 0
- layer 19: max 0.4415, p99 0.3279, p99.9 0.3912; at or above 0.1: 7302, 0.2: 2209, 0.5: 0
- layer 20: max 0.3726, p99 0.2696, p99.9 0.3438; at or above 0.1: 5981, 0.2: 816, 0.5: 0
- layer 21: max 0.3797, p99 0.2768, p99.9 0.3410; at or above 0.1: 6615, 0.2: 1085, 0.5: 0
- layer 22: max 0.3535, p99 0.2943, p99.9 0.3305; at or above 0.1: 7553, 0.2: 2744, 0.5: 0
- layer 23: max 0.4111, p99 0.3186, p99.9 0.3758; at or above 0.1: 6504, 0.2: 2118, 0.5: 0
- layer 24: max 0.3225, p99 0.2095, p99.9 0.2671; at or above 0.1: 4262, 0.2: 129, 0.5: 0
- layer 25: max 0.2863, p99 0.2070, p99.9 0.2429; at or above 0.1: 4039, 0.2: 119, 0.5: 0
- layer 26: max 0.2792, p99 0.2022, p99.9 0.2447; at or above 0.1: 2915, 0.2: 93, 0.5: 0
- layer 27: max 0.2882, p99 0.2154, p99.9 0.2537; at or above 0.1: 3211, 0.2: 183, 0.5: 0
- layer 28: max 0.2102, p99 0.1562, p99.9 0.1840; at or above 0.1: 1320, 0.2: 2, 0.5: 0
- layer 29: max 0.2024, p99 0.1007, p99.9 0.1554; at or above 0.1: 88, 0.2: 1, 0.5: 0
