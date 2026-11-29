# Feasibility look, A0.28 Tier 2: one calibration pass, nemotron

Exploratory (A0.28). It supports no claim of section 1 of the protocol and uses no validation or test item.

- Model: `mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit`, snapshot `55ac8c89261109b36c04371cd3f479a4594208c8`.
- Calibration: 96 prompts of draw D1 ({'code': 32, 'general': 32, 'math': 32}), greedy completions of at most 256 new tokens, 8,150 prompt tokens and 21,350 generated tokens, 71 completions cut by the limit, 0 empty. Ties at the 6-th place: 488 of 678,500 (layer, token) pairs.
- Layers: 23 MoE layers of 128 experts, top-6, 8,128 pairs per layer, 2,048 probe tokens per layer.
- Commit: 1c094b4b66d32b8322c8160411f963ba6ea0b96f (with uncommitted changes).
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
  - the tie rule of I6 (A0.30, corrected by A0.31) reads the ranking values of the float32 reference gate (`adapter.route`); the gates and the layer output are compared on the tokens where the two selected sets are equal, the shared branch on every token
  - A0.29 is applied to (c): a group of removed experts none of whose members a calibration token selected gets no new row, is reported as "no row: members never selected", counts as a new-row share of 0, and keeps the share of its members in the full model; the groups, layers and experts concerned and the experts never selected per layer are reported, at the one rate of (c), 50%, and the never-selected experts the REAP set removes at each rate

## Definitions

- pair_cosine: Pair cosine (A0.9 d, A0.26): the cosine between the outputs of two experts of a layer on the probe, averaged over probe tokens (the A0.3 similarity). The outputs are those of the dequantized 4-bit experts in float32, on the expert input computed from the probe hidden states of the calibration run (the state that enters the router; for Gemma 4 the experts read its normalization).
- coselected_cosine: The same cosine averaged over the probe tokens whose top-k (the gate rule of the model, float32, on the probe hidden states) holds both experts, for the pairs with at least 20 such tokens.
- similar_pair: A pair with a cosine at or above 0.5 (A0.26).
- gate_share: Removed gate share: the sum over tokens of the gates that the model applies to the experts removed at that rate by the REAP kept set, divided by the sum of all applied gates (one set of k per token). Applied gate: the factor the expert output is multiplied by.
- selection_share: Removed selection share: the number of top-k selections of the tokens that go to the removed experts, divided by the number of selections (k times the number of tokens).
- new_row_share: New-row selection share: the share of probe tokens whose top-k, over the kept rows and the new rows, holds the new row, by the ranking score of the gate. Members' share: the share of probe tokens whose top-k in the full model holds at least one member of the group.

## (a) Pairs of experts, pooled over the 23 layers (186,944 pairs)

| tokens | pairs | max | p99 | p99.9 | at or above 0.1 | at or above 0.2 | at or above 0.5 |
|---|---|---|---|---|---|---|---|
| all probe tokens | 186,944 | 0.1649 | 0.0449 | 0.0625 | 11 (0.0059%) | 0 (0.0000%) | 0 (0.0000%) |
| co-selected tokens (2,384 eligible pairs, shares of all pairs) | 186,944 | 0.4705 | 0.2474 | 0.4195 | 565 (0.3022%) | 58 (0.0310%) | 0 (0.0000%) |

Pairs at or above 0.5: 0 on all probe tokens, in 0 layers; 0 on the co-selected tokens, in 0 layers. On the co-selected tokens, shares of the eligible pairs: at or above 0.2 2.4329%, at or above 0.5 0.0000%.

### The ten highest pairs, pooled, on all probe tokens

- layer 51, pair 1: experts (58, 74), cosine 0.1649, probe tokens with both selected 116; expert 58 frequency rank 4 (2405 selections), REAP kept at 50%; expert 74 frequency rank 6 (2350 selections), REAP kept at 50%
- layer 22, pair 2: experts (81, 99), cosine 0.1647, probe tokens with both selected 66; expert 81 frequency rank 82 (1158 selections), REAP kept at 50%; expert 99 frequency rank 56 (1375 selections), REAP kept at 50%
- layer 1, pair 3: experts (34, 60), cosine 0.1507, probe tokens with both selected 72; expert 34 frequency rank 11 (1896 selections), REAP kept at 50%; expert 60 frequency rank 2 (2062 selections), REAP kept at 50%
- layer 51, pair 4: experts (14, 66), cosine 0.1171, probe tokens with both selected 7; expert 14 frequency rank 123 (647 selections), REAP kept at 50%; expert 66 frequency rank 70 (1291 selections), REAP kept at 50%
- layer 17, pair 5: experts (77, 93), cosine 0.1081, probe tokens with both selected 59; expert 77 frequency rank 10 (2395 selections), REAP kept at 50%; expert 93 frequency rank 66 (1247 selections), REAP kept at 50%
- layer 22, pair 6: experts (6, 51), cosine 0.1063, probe tokens with both selected 20; expert 6 frequency rank 87 (1123 selections), REAP removed at 50%; expert 51 frequency rank 102 (988 selections), REAP kept at 50%
- layer 51, pair 7: experts (4, 69), cosine 0.1049, probe tokens with both selected 35; expert 4 frequency rank 107 (811 selections), REAP kept at 50%; expert 69 frequency rank 119 (692 selections), REAP kept at 50%
- layer 29, pair 8: experts (97, 104), cosine 0.1044, probe tokens with both selected 49; expert 97 frequency rank 14 (2069 selections), REAP kept at 50%; expert 104 frequency rank 85 (1139 selections), REAP kept at 50%
- layer 29, pair 9: experts (1, 101), cosine 0.1023, probe tokens with both selected 32; expert 1 frequency rank 56 (1373 selections), REAP removed at 50%; expert 101 frequency rank 52 (1401 selections), REAP removed at 50%
- layer 51, pair 10: experts (14, 50), cosine 0.1020, probe tokens with both selected 21; expert 14 frequency rank 123 (647 selections), REAP kept at 50%; expert 50 frequency rank 115 (722 selections), REAP removed at 50%

## (b) Share of the routing that goes to the removed experts (REAP kept set)

Mean over the layers of the row, on all calibration tokens.

| layers | 25%: gate mass | 25%: selections | 50%: gate mass | 50%: selections | 75%: gate mass | 75%: selections |
|---|---|---|---|---|---|---|
| first 8 (layers 1 to 17) | 0.208 | 0.223 | 0.446 | 0.468 | 0.702 | 0.721 |
| middle (layers 20 to 34) | 0.175 | 0.191 | 0.412 | 0.435 | 0.695 | 0.717 |
| last 8 (layers 36 to 51) | 0.187 | 0.206 | 0.429 | 0.455 | 0.680 | 0.706 |
| all 23 layers | 0.191 | 0.207 | 0.430 | 0.454 | 0.692 | 0.715 |

Mean over the layers of the row, on the probe tokens.

| layers | 25%: gate mass | 25%: selections | 50%: gate mass | 50%: selections | 75%: gate mass | 75%: selections |
|---|---|---|---|---|---|---|
| first 8 (layers 1 to 17) | 0.207 | 0.221 | 0.446 | 0.468 | 0.701 | 0.721 |
| middle (layers 20 to 34) | 0.174 | 0.189 | 0.408 | 0.432 | 0.692 | 0.713 |
| last 8 (layers 36 to 51) | 0.184 | 0.202 | 0.425 | 0.451 | 0.677 | 0.703 |
| all 23 layers | 0.189 | 0.205 | 0.427 | 0.451 | 0.690 | 0.713 |

## (c) Selection share of the new router rows at 50% removed

Shares of the probe tokens. S1-avg: one soup of all removed experts, one new row. S4-avg: four soups, four new rows, in the order of their smallest member (a group number means nothing across layers). A mean over layers is a mean of per-layer shares.

| arm | group | groups with no row | new row share (mean) | (layers min to max) | members' share (mean) | mean members in top-k |
|---|---|---|---|---|---|---|
| S1-avg | 0 | 0 of 23 layers | 0.0297% | 0.0000% to 0.4883% | 97.2423% | 2.758 |
| S1-avg | all rows | 0 of 23 groups | 0.0297% | 0.0000% to 0.4883% | 97.2423% | 2.758 |
| S4-avg | 0 | 0 of 23 layers | 0.1529% | 0.0000% to 2.8320% | 82.9441% | 2.097 |
| S4-avg | 1 | 0 of 23 layers | 2.5093% | 0.0000% to 13.6719% | 29.5856% | 0.586 |
| S4-avg | 2 | 0 of 23 layers | 4.4582% | 0.1953% to 15.1367% | 10.8929% | 0.124 |
| S4-avg | 3 | 0 of 23 layers | 6.6640% | 0.0000% to 15.9668% | 9.2455% | 0.101 |
| S4-avg | all rows | 0 of 92 groups | 3.4461% | 0.0000% to 15.9668% | 33.1670% | 0.727 |

A group none of whose members any calibration token selected gets no new row (A0.29): it counts as a new-row share of 0 in the means above, and its members' share in the full model is still reported.

## Groups with no row and experts never selected (A0.29)

- S1-avg at 50% removed: no group without a row.
- S4-avg at 50% removed: no group without a row.

Experts never selected on the calibration run: 0 in 0 of 23 layers. Per layer (layer: experts): 1: 0, 3: 0, 6: 0, 8: 0, 10: 0, 13: 0, 15: 0, 17: 0, 20: 0, 22: 0, 24: 0, 27: 0, 29: 0, 31: 0, 34: 0, 36: 0, 38: 0, 40: 0, 43: 0, 45: 0, 47: 0, 49: 0, 51: 0.
Of them, the experts that the REAP kept set removes: 25% removed: 0; 50% removed: 0; 75% removed: 0.

## Per layer, all pairs

- layer 1: max 0.1507, p99 0.0363, p99.9 0.0528; at or above 0.1: 1, 0.2: 0, 0.5: 0
- layer 3: max 0.0930, p99 0.0587, p99.9 0.0756; at or above 0.1: 0, 0.2: 0, 0.5: 0
- layer 6: max 0.0990, p99 0.0450, p99.9 0.0594; at or above 0.1: 0, 0.2: 0, 0.5: 0
- layer 8: max 0.0565, p99 0.0361, p99.9 0.0479; at or above 0.1: 0, 0.2: 0, 0.5: 0
- layer 10: max 0.0602, p99 0.0379, p99.9 0.0460; at or above 0.1: 0, 0.2: 0, 0.5: 0
- layer 13: max 0.0744, p99 0.0461, p99.9 0.0574; at or above 0.1: 0, 0.2: 0, 0.5: 0
- layer 15: max 0.0816, p99 0.0445, p99.9 0.0606; at or above 0.1: 0, 0.2: 0, 0.5: 0
- layer 17: max 0.1081, p99 0.0470, p99.9 0.0637; at or above 0.1: 1, 0.2: 0, 0.5: 0
- layer 20: max 0.0791, p99 0.0481, p99.9 0.0612; at or above 0.1: 0, 0.2: 0, 0.5: 0
- layer 22: max 0.1647, p99 0.0551, p99.9 0.0797; at or above 0.1: 3, 0.2: 0, 0.5: 0
- layer 24: max 0.0867, p99 0.0431, p99.9 0.0550; at or above 0.1: 0, 0.2: 0, 0.5: 0
- layer 27: max 0.0888, p99 0.0460, p99.9 0.0644; at or above 0.1: 0, 0.2: 0, 0.5: 0
- layer 29: max 0.1044, p99 0.0514, p99.9 0.0789; at or above 0.1: 2, 0.2: 0, 0.5: 0
- layer 31: max 0.0691, p99 0.0348, p99.9 0.0509; at or above 0.1: 0, 0.2: 0, 0.5: 0
- layer 34: max 0.0601, p99 0.0208, p99.9 0.0327; at or above 0.1: 0, 0.2: 0, 0.5: 0
- layer 36: max 0.0647, p99 0.0233, p99.9 0.0357; at or above 0.1: 0, 0.2: 0, 0.5: 0
- layer 38: max 0.0329, p99 0.0173, p99.9 0.0238; at or above 0.1: 0, 0.2: 0, 0.5: 0
- layer 40: max 0.0273, p99 0.0144, p99.9 0.0220; at or above 0.1: 0, 0.2: 0, 0.5: 0
- layer 43: max 0.0286, p99 0.0101, p99.9 0.0177; at or above 0.1: 0, 0.2: 0, 0.5: 0
- layer 45: max 0.0254, p99 0.0093, p99.9 0.0145; at or above 0.1: 0, 0.2: 0, 0.5: 0
- layer 47: max 0.0441, p99 0.0148, p99.9 0.0280; at or above 0.1: 0, 0.2: 0, 0.5: 0
- layer 49: max 0.0541, p99 0.0175, p99.9 0.0312; at or above 0.1: 0, 0.2: 0, 0.5: 0
- layer 51: max 0.1649, p99 0.0424, p99.9 0.0892; at or above 0.1: 4, 0.2: 0, 0.5: 0
