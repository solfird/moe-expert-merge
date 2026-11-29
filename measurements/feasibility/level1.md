# Feasibility look, Level 1: one small calibration pass

Exploratory (A0.17). It supports no claim of section 1 of the protocol and uses no validation or test item.

Reading rule. Level 1 measures a surrogate. A lower layer error for soups than for pruning is called "encouraging". A higher one is called "discouraging". Neither is called a result. (A0.17)

Caveat. The probe hidden states come from the full model, so the error is measured one layer at a time with correct inputs; the accumulation of error across layers is not measured.

- Prompts: 96 calibration prompts of draw D1 (32 per source), greedy completions of at most 256 new tokens, 7,752 prompt tokens and 23,164 generated tokens, 77 completions cut by the limit.
- Probe: 2,048 hidden states per layer, the same token positions in every layer (A0.14).
- Layers: 40 MoE layers of 256 experts, top-8. Rates: 25% and 50% removed, REAP kept set.
- Commit: bdc99cee5654e322b5a41c26ae398d9dc1a35759 (clean).
- Deviations and choices to be recorded by the author:
  - prompts: the first 32 prompts of each source of draw D1 in item file order, as A0.17 says (32 per source); the completions file holds these prompts only
  - the REAP kept set and the hidden states come from the 4-bit model (A0.19: our own conversion of the full model); the layer outputs are computed from the full-precision vendor weights in float32 (A0.18 does the same for the similarity)
  - layer error is the mean over probe tokens of the per-token ratio of norms, not a ratio of summed norms
  - the cosine of a zero routed output with the full output is 0, and the tokens concerned are counted
  - controls of the beats count: S1-avg against S1-rep, S4-avg and S4-align against S4-rep, B-soup1 against B-const, B-soup4 against B-rep4 and B-const
  - pooled Spearman: one correlation over the experts of all layers with the raw scores, as in Amazon's Figure S4
  - routing entropy is measured on the probe tokens, not on all calibration tokens
  - token limit of the completions: 256, given on the command line
  - ties in the beats count are not counted as lower
- No label (encouraging or discouraging) is applied below: A0.17 does not say how counts of layers become a label, so the author reads the tables and the counts.

## Definitions

- Every distribution is shown as its 5th, 25th, 50th, 75th and 95th percentiles (linear interpolation between order statistics) and its mean.
- Layer error: for one layer, one arm and one rate, the mean over probe tokens of the norm of the difference between the arm's routed output and the full layer's routed output, divided by the norm of the full layer's routed output, in float32 on the hidden states that the full model feeds to that layer.
- Layer cosine: the mean over probe tokens of the cosine between the arm's routed output and the full layer's routed output, taken as 0 for a token on which the arm's routed output is the zero vector.
- Removed gate share: the sum over probe tokens of the top-8 gates that the original router gives to the experts removed at that rate by the REAP kept set, divided by the sum of all top-8 gates (one per probe token).
- Removed selection share: the number of top-8 selections of the probe tokens that go to the removed experts, divided by the number of selections (8 times the number of probe tokens).
- Expert-output cosine (A0.9 d): the cosine between the outputs of two experts of a layer on the probe hidden states, averaged over probe tokens (the A0.3 similarity), shown as a distribution over pairs; within counts the pairs of removed experts in the same soup group of S4-avg or of B-soup4, across counts the pairs of removed experts in different groups.
- Spearman agreement (R1 a): the Spearman rank correlation, with average ranks for ties, between the REAP score of each expert and the diagonal of HOPE's F matrix, over the experts of one layer, and pooled over all experts of all layers taken together.
- Routing entropy ratio (arXiv 2609.04453): the mean over probe tokens of the Shannon entropy, in bits, of the router's softmax over all experts, divided by log2 of the number of experts.
- Beats count: the number of layers in which the layer error of a soup arm is lower than the layer error of P-REAP, and lower than the layer error of its control arm or arms.

Arms (N is the number of experts left, 192 at 25% removed, 128 at 50% removed):

- **P-REAP**: the N experts with the best REAP score stay and the others are deleted; stock format, so the router keeps N rows, and the top-8 of the softmax over those rows gets its gates divided by their sum
- **S1-avg**: N-1 experts by REAP score plus one soup, the uniform average of all removed experts, behind one new router row; stock format
- **S1-rep**: as S1-avg with the best-REAP removed expert, unchanged, in place of the soup; same new router row
- **S4-avg**: N-4 experts by REAP score plus four soups, one per group of removed experts (average-linkage clustering of the probe similarity), uniform average, each behind a new router row; stock format
- **S4-rep**: as S4-avg with the best-REAP member of each group, unchanged; same new router rows
- **S4-align**: as S4-avg after the hidden units of each member are matched to those of the group's best member on the probe (Hungarian assignment of activation correlations)
- **B-zero**: the P-REAP kept set with the original router over all rows: a selected removed expert adds nothing and the gates are not renormalized
- **B-const**: as B-zero, and a selected removed expert adds its gate times its constant, its mean output over the calibration tokens that selected it
- **B-rep4**: as B-zero, and a selected removed expert is answered by the best-REAP member of its group (four groups of the removed set), unchanged, with the sum of the gates that point to the group
- **B-soup1**: as B-zero, and all removed experts are answered by one soup, the uniform average of the removed experts, with the sum of the selected gates
- **B-soup4**: as B-rep4 with the uniform-average soup of the group in place of its best member

Control arms used for the beats count (a choice of this tool, A0.2 names only S1-rep and S4-rep): S1-avg against S1-rep; S4-avg against S4-rep; S4-align against S4-rep; B-soup1 against B-const; B-soup4 against B-rep4, B-const.

## Layer error and cosine, 25% removed (192 experts kept)

Each cell is the layer error, then the layer cosine, each the mean over the layers of the row.

| layers | P-REAP | B-zero | B-const | B-rep4 | B-soup1 | B-soup4 | S1-avg | S1-rep | S4-avg | S4-rep | S4-align |
|---|---|---|---|---|---|---|---|---|---|---|---|
| first 8 (layers 0 to 7) | 0.252 / 0.929 | 0.183 / 0.949 | 0.175 / 0.956 | 0.288 / 0.912 | 0.183 / 0.949 | 0.182 / 0.950 | 0.254 / 0.929 | 0.254 / 0.929 | 0.263 / 0.925 | 0.263 / 0.925 | 0.263 / 0.925 |
| middle (layers 8 to 31) | 0.213 / 0.956 | 0.124 / 0.972 | 0.125 / 0.974 | 0.273 / 0.945 | 0.124 / 0.972 | 0.123 / 0.972 | 0.218 / 0.955 | 0.218 / 0.955 | 0.222 / 0.953 | 0.222 / 0.953 | 0.222 / 0.953 |
| last 8 (layers 32 to 39) | 0.146 / 0.970 | 0.088 / 0.984 | 0.083 / 0.987 | 0.171 / 0.959 | 0.088 / 0.984 | 0.086 / 0.985 | 0.147 / 0.970 | 0.147 / 0.970 | 0.147 / 0.970 | 0.147 / 0.970 | 0.147 / 0.970 |
| all 40 layers | 0.207 / 0.954 | 0.129 / 0.970 | 0.127 / 0.973 | 0.256 / 0.941 | 0.129 / 0.970 | 0.128 / 0.970 | 0.211 / 0.953 | 0.211 / 0.953 | 0.215 / 0.951 | 0.215 / 0.951 | 0.215 / 0.951 |

Soup arms with a lower layer error than P-REAP, and than their control, in how many of the 40 layers (the beats count):

- S1-avg: lower than P-REAP in 2 of 40 layers; lower than S1-rep in 0 of 40 layers.
- S4-avg: lower than P-REAP in 6 of 40 layers; lower than S4-rep in 11 of 40 layers.
- S4-align: lower than P-REAP in 6 of 40 layers; lower than S4-rep in 11 of 40 layers.
- B-soup1: lower than P-REAP in 40 of 40 layers; lower than B-const in 13 of 40 layers.
- B-soup4: lower than P-REAP in 40 of 40 layers; lower than B-rep4 in 40 of 40 layers; lower than B-const in 17 of 40 layers.

## Layer error and cosine, 50% removed (128 experts kept)

Each cell is the layer error, then the layer cosine, each the mean over the layers of the row.

| layers | P-REAP | B-zero | B-const | B-rep4 | B-soup1 | B-soup4 | S1-avg | S1-rep | S4-avg | S4-rep | S4-align |
|---|---|---|---|---|---|---|---|---|---|---|---|
| first 8 (layers 0 to 7) | 0.491 / 0.832 | 0.357 / 0.860 | 0.342 / 0.885 | 0.617 / 0.771 | 0.357 / 0.860 | 0.356 / 0.862 | 0.495 / 0.830 | 0.495 / 0.830 | 0.507 / 0.824 | 0.507 / 0.825 | 0.507 / 0.825 |
| middle (layers 8 to 31) | 0.445 / 0.887 | 0.288 / 0.913 | 0.283 / 0.925 | 0.565 / 0.845 | 0.288 / 0.913 | 0.289 / 0.915 | 0.449 / 0.885 | 0.449 / 0.885 | 0.457 / 0.881 | 0.459 / 0.881 | 0.457 / 0.881 |
| last 8 (layers 32 to 39) | 0.311 / 0.924 | 0.205 / 0.947 | 0.194 / 0.955 | 0.380 / 0.893 | 0.205 / 0.947 | 0.204 / 0.948 | 0.314 / 0.923 | 0.314 / 0.923 | 0.326 / 0.919 | 0.326 / 0.919 | 0.326 / 0.919 |
| all 40 layers | 0.427 / 0.883 | 0.285 / 0.909 | 0.277 / 0.923 | 0.539 / 0.840 | 0.285 / 0.910 | 0.285 / 0.911 | 0.431 / 0.882 | 0.431 / 0.882 | 0.441 / 0.877 | 0.442 / 0.877 | 0.441 / 0.877 |

Soup arms with a lower layer error than P-REAP, and than their control, in how many of the 40 layers (the beats count):

- S1-avg: lower than P-REAP in 0 of 40 layers; lower than S1-rep in 0 of 40 layers.
- S4-avg: lower than P-REAP in 3 of 40 layers; lower than S4-rep in 23 of 40 layers.
- S4-align: lower than P-REAP in 3 of 40 layers; lower than S4-rep in 23 of 40 layers.
- B-soup1: lower than P-REAP in 40 of 40 layers; lower than B-const in 4 of 40 layers.
- B-soup4: lower than P-REAP in 40 of 40 layers; lower than B-rep4 in 40 of 40 layers; lower than B-const in 5 of 40 layers.

## Routing to the removed experts

Removed gate share and removed selection share on the probe, mean over the layers of the row.

| layers | 25%: gate mass | 25%: selections | 50%: gate mass | 50%: selections |
|---|---|---|---|---|
| first 8 (layers 0 to 7) | 0.171 | 0.204 | 0.369 | 0.416 |
| middle (layers 8 to 31) | 0.124 | 0.153 | 0.273 | 0.321 |
| last 8 (layers 32 to 39) | 0.121 | 0.149 | 0.250 | 0.296 |
| all 40 layers | 0.133 | 0.162 | 0.287 | 0.335 |

Over all calibration tokens (from the statistics of the run), mean over all layers: 25%: gate mass 0.138, selections 0.168; 50%: gate mass 0.293, selections 0.342.

## Expert-output cosines on the probe

Each cell is the mean over the layers of the per-layer percentile or mean of the distribution over pairs; layers without such a pair are left out.

| pairs | q05 | q25 | q50 | q75 | q95 | mean |
|---|---|---|---|---|---|---|
| all pairs of the layer | -0.001 | 0.001 | 0.003 | 0.007 | 0.015 | 0.005 |
| 25%: removed experts | -0.001 | 0.001 | 0.003 | 0.006 | 0.011 | 0.004 |
| 25%: within S4-avg groups | 0.000 | 0.002 | 0.004 | 0.007 | 0.013 | 0.005 |
| 25%: across S4-avg groups | -0.001 | 0.000 | 0.001 | 0.002 | 0.003 | 0.001 |
| 25%: within B-soup4 groups | 0.000 | 0.002 | 0.004 | 0.007 | 0.013 | 0.005 |
| 25%: across B-soup4 groups | -0.001 | 0.000 | 0.001 | 0.002 | 0.003 | 0.001 |
| 50%: removed experts | -0.001 | 0.001 | 0.003 | 0.006 | 0.014 | 0.004 |
| 50%: within S4-avg groups | 0.000 | 0.002 | 0.004 | 0.008 | 0.016 | 0.006 |
| 50%: across S4-avg groups | -0.001 | 0.000 | 0.001 | 0.002 | 0.003 | 0.001 |
| 50%: within B-soup4 groups | 0.000 | 0.002 | 0.004 | 0.008 | 0.015 | 0.006 |
| 50%: across B-soup4 groups | -0.001 | 0.000 | 0.001 | 0.002 | 0.003 | 0.001 |

## R1 (a) and routing entropy

Pooled over 10,240 experts of 40 layers: Spearman 0.981 (Amazon, pooled, Qwen3.5-122B: 0.988; the protocol gives it as the target of R1 a).

| layers | Spearman (per layer) | experts selected at least once | entropy ratio |
|---|---|---|---|
| first 8 (layers 0 to 7) | 0.898 | 256.0 | 0.930 |
| middle (layers 8 to 31) | 0.978 | 256.0 | 0.933 |
| last 8 (layers 32 to 39) | 0.982 | 255.2 | 0.947 |
| all 40 layers | 0.963 | 255.8 | 0.935 |

40 of 40 layers have an entropy ratio above 0.85, the soft guideline of arXiv 2609.04453 for over-dispersed routing (not a pass rule here).
