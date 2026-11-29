# Checks and numbers behind the report

The tables of the checks, the numbers behind statements of the text and the Qwen 4-bit control. They are written by `analysis/tables_gen.py` from the result files, like the tables of the report.

## Does each arm compute what a slow reference, written from the model's own code, computes? Checked on probe tokens. Layers: the layers compared. Exact ties: among the tokens where two experts tie exactly for the last selected place, the number where the two implementations picked different experts. Every arm was checked before its answers were scored.

| Model | Arm | Removed | Draw | Layers | Result | Exact ties |
|---|---|---|---|---|---|---|
| Qwen | Full model | - | - | 0, 13, 26, 39 | passed | none |
| Gemma | Full model | - | - | 0, 15, 29 | passed | none |
| Nemotron | Full model | - | - | 1, 27, 51 | passed | 2 of 3 |
| Gemma | One soup | 50% | 1 | 0, 15, 29 | passed | 0 of 0 |
| Gemma | One soup | 75% | 1 | 0, 15, 29 | passed | 0 of 0 |
| Gemma | Four aligned soups | 50% | 1 | 0, 15, 29 | passed | 0 of 0 |
| Gemma | Four aligned soups | 75% | 1 | 0, 15, 29 | passed | 0 of 0 |
| Gemma | Answer nothing | 50% | 1 | 0, 15, 29 | passed | 0 of 0 |
| Gemma | Answer nothing | 75% | 1 | 0, 15, 29 | passed | 0 of 0 |
| Gemma | Standard pruning | 50% | 1 | 0, 15, 29 | passed | 0 of 0 |
| Gemma | Standard pruning | 75% | 1 | 0, 15, 29 | passed | 0 of 0 |
| Gemma | Merged soup behind its own row | 50% | 1 | 0, 15, 29 | passed | 0 of 0 |
| Gemma | Real expert behind the row | 50% | 1 | 0, 15, 29 | passed | 0 of 0 |
| Gemma | Zero expert behind the row | 50% | 1 | 0, 15, 29 | passed | 0 of 0 |
| Gemma | Four aligned soups | 50% | 2 | 0, 15, 29 | passed | 0 of 0 |
| Gemma | Four aligned soups | 75% | 2 | 0, 15, 29 | passed | 0 of 0 |
| Gemma | Answer nothing | 50% | 2 | 0, 15, 29 | passed | 0 of 0 |
| Gemma | Answer nothing | 75% | 2 | 0, 15, 29 | passed | 0 of 0 |
| Gemma | Standard pruning | 50% | 2 | 0, 15, 29 | passed | 0 of 0 |
| Gemma | Standard pruning | 75% | 2 | 0, 15, 29 | passed | 0 of 0 |
| Nemotron | One soup | 50% | 1 | 1, 27, 51 | passed | 2 of 3 |
| Nemotron | One soup | 75% | 1 | 1, 27, 51 | passed | 2 of 3 |
| Nemotron | Four aligned soups | 50% | 1 | 1, 27, 51 | passed | 2 of 3 |
| Nemotron | Four aligned soups | 75% | 1 | 1, 27, 51 | passed | 2 of 3 |
| Nemotron | Answer nothing | 50% | 1 | 1, 27, 51 | passed | 2 of 3 |
| Nemotron | Answer nothing | 75% | 1 | 1, 27, 51 | passed | 2 of 3 |
| Nemotron | Standard pruning | 50% | 1 | 1, 27, 51 | passed | 0 of 1 |
| Nemotron | Standard pruning | 75% | 1 | 1, 27, 51 | passed | 3 of 3 |

## Check that the kept experts are unchanged. For every built Qwen model, the stored 4-bit weight tensors of each kept expert are compared with the full model's. They must be identical.

| Arm | Removed | Layers | Tensors compared | Differences |
|---|---|---|---|---|
| Standard pruning | 50% | 40 | 61,440 | 0 |
| Standard pruning | 75% | 40 | 30,720 | 0 |
| Stock format, one soup | 50% | 40 | 60,960 | 0 |
| Stock format, one real expert | 50% | 40 | 60,960 | 0 |

## Check of the two merge recipes on one layer of Qwen3.5-35B-A3B: the layer built by the recipe, run on probe tokens, is compared with the slow reference. Gap: the largest difference found. Limit: the largest difference the check allows.

| Recipe | Removed | Layer | Probe tokens | Problems | Largest gap | Limit |
|---|---|---|---|---|---|---|
| Four aligned soups | 50% | 20 | 48 | 0 | 1.416e-07 | 1.327e-06 |
| Four aligned soups | 75% | 20 | 48 | 0 | 1.416e-07 | 1.227e-06 |
| TIES | 50% | 20 | 48 | 0 | 1.490e-07 | 4.813e-06 |
| TIES | 75% | 20 | 48 | 0 | 2.384e-07 | 4.822e-06 |

## Independent recheck. A second script that imports no study code recomputes a sample of the published values from the raw weights or records and compares them.

| Model | Values | Checked | From | Mismatches |
|---|---|---|---|---|
| Qwen | pair counts | 8,959 | weights | 0 |
| Qwen | summary rows | 2,471 | records | 0 |
| Qwen 4-bit | pair counts | 549 | weights | 0 |
| Qwen | shared component | 372 | weights | 0 |
| Qwen 4-bit | shared component | 372 | weights | 0 |
| Gemma | tier 1 and 2 values | 1,150 | weights | 0 |
| Gemma | shared component | 620 | weights | 2 |
| Gemma | generated answers | 16,420 | records | 0 |
| Nemotron | tier 1 and 2 values | 1,150 | weights | 0 |
| Nemotron | shared component | 620 | weights | 0 |

## Numbers behind statements in the text that no other table or figure carries.

| Statement | Numbers |
|---|---|
| Expert weights, section 3 | Qwen3.5-35B-A3B: difference from the mean expert 0.997 of an expert, sign agreement 0.501, mean expert 0.076 of an expert's norm; Gemma: difference from the mean expert 0.995 of an expert, sign agreement 0.501, mean expert 0.102 of an expert's norm; Nemotron: difference from the mean expert 0.990 of an expert, sign agreement 0.500, mean expert 0.143 of an expert's norm. |
| Pairs of expert outputs, section 3 | Qwen3.5-35B-A3B: 1,305,600 pairs; at 0.1 or more 5,547, at 0.2 or more 599, at 0.5 or more 1; largest 0.52; Gemma: 243,840 pairs; at 0.1 or more 165,697, at 0.2 or more 66,400, at 0.5 or more 61; largest 0.56; Nemotron: 186,944 pairs; at 0.1 or more 11, at 0.2 or more 0, at 0.5 or more 0; largest 0.16. |
| Pairs with the mean output removed, section 3 | Qwen3.5-35B-A3B: at 0.1 or more 915, at 0.2 or more 56, at 0.5 or more 0; largest 0.49; Gemma: at 0.1 or more 1,321, at 0.2 or more 404, at 0.5 or more 39; largest 0.57; Nemotron: at 0.1 or more 1,630, at 0.2 or more 8, at 0.5 or more 0; largest 0.27. |
| The shared output component, section 3 | Qwen3.5-35B-A3B: the mean output carries 0.8% of the output energy (layers from 0.5% to 4.0%); cosine of an expert with the mean output 0.09; Gemma: the mean output carries 12.0% of the output energy (layers from 1.8% to 19.9%); cosine of an expert with the mean output 0.38; Nemotron: the mean output carries 2.2% of the output energy (layers from 1.2% to 3.3%); cosine of an expert with the mean output 0.13. |
| What the removed experts hold, section 2 | Share of gate weight on the calibration tokens, at 25%, 50% and 75% removed. Qwen3.5-35B-A3B: 13.8%, 29.3%; Gemma: 17.7%, 43.1%, 71.2%; Nemotron: 19.1%, 43.0%, 69.2%. Share of the selections that go to a removed expert, same order: Qwen3.5-35B-A3B: 16.8%, 34.2%; Gemma: 19.2%, 45.7%, 73.8%; Nemotron: 20.7%, 45.4%, 71.5%. |
| Four soups in the stock format, section 4 | New router rows and their members, share of probe tokens that pick one. Qwen3.5-35B-A3B: rows 1.0%, members 33.1%; Gemma: rows 28.9%, members 26.7%; Nemotron: rows 3.4%, members 33.2%. |
| Qwen, answers that differ, section 5 | Out of 250 items, the number that differ from answer nothing at 50% removed: standard pruning 9, one soup 6, four soups 7, four aligned soups 6, TIES 213. At 75% removed: four soups 12, four aligned soups 11, TIES 176. |
| Qwen, largest gaps, section 5 | At 50% removed, the largest gap to the full model, TIES excluded, is 10 points of a family score; at 75% removed 28. The smallest gap of TIES to answer nothing is 68 points at 50% and 52 at 75% removed. |
| Qwen, standard pruning against answer nothing at 75% removed, section 5 | 30 items differ, 8 correct only for answer nothing and 22 only for standard pruning. |
| Gemma, merged soup against its controls, section 6 | Out of 250 items, 21 differ between the merged soup and the zero expert (11 correct only for the soup, 10 only for the zero expert), against 161 between the merged soup and the real expert. The largest gap in a family is 6 points. |
| Gemma, four aligned soups against answer nothing, section 6 | At 50% removed, draw 1: 44 items differ, 38 for the soups; draw 2: 37 differ, 22 for the soups. At 75% removed, draw 1: 28 differ, 26 for the soups. |
| Gemma, standard pruning against answer nothing, section 6 | At 50% removed, draw 1: 50 items differ, 35 for standard pruning. At 75% removed: 28 differ, 26 for standard pruning. |
| The one-soup arm on Qwen, section 4 | In the stock format the soup merges 129 removed experts; in the redirect format, 128. Tokens that picked at least one member, in the redirect format: 88.1%. Layers of Qwen: 40; the averaged row is in no token's top choices in any of them. |
| The cluster of similar pairs on Gemma, section 3 | With the mean output removed, 39 pairs reach 0.5, in 2 of 30 layers. Before the mean is removed, 27% of pairs reach 0.2; afterwards 0.17%. |
| Draws and noise, section 6 | The largest shift between the two calibration draws is 30 points: the four aligned soups on short answers at 50% removed, 20 to 5 of 50. Answer nothing alone moves by 7 classification items, 14 points, at 50% removed. |
| Math at 75% removed on Gemma, section 6 | Four aligned soups against answer nothing: 11 against 1 correct of 100 on the first draw, 10 against 0 on the second. |
| Short answers on Gemma, section 6 | Four aligned soups against answer nothing at 50% removed: 20 against 4 of 50 on the first draw, 5 against 1 on the second. The full model gets 16. |
| The no-model baseline, section 2 | Correct items of an empty answer: 0 of 100 on math, 0 of 50 on code, 0 of 50 on short QA. Correct items of the majority label on classification: 11 of 50. |
| Checks, section 2 | Parity on 3 layers of Gemma for 17 specifications, on 3 layers of Nemotron for 8 specifications, and on 4 layers of the Qwen full model, within 1e-05. Rescore of code answers: 850 Qwen records, 800 Gemma records and 450 Nemotron records; on Nemotron, 0 mismatches, and 0 in a second rescore of 2,250 records. |
| Items and calibration, section 2 | 96 calibration prompts, a probe of 2,048 tokens, 250 design items; resolution 8 points, and a wide margin of 16. |

## Error of one layer at a time on Qwen3.5-35B-A3B: how far a layer's output moves from the full model's, as a share of the size of the full model's output, averaged over probe tokens and then over layers. Each layer is fed the full model's own input, so errors do not build up from layer to layer. Columns: 25% and 50% removed.

| Arm | 25% removed | 50% removed |
|---|---|---|
| Standard pruning | 0.207 | 0.427 |
| Answer nothing | 0.129 | 0.285 |
| Constant output for a removed expert | 0.127 | 0.277 |
| Four real experts, one per group | 0.256 | 0.539 |
| One soup | 0.129 | 0.285 |
| Four soups | 0.128 | 0.285 |
| Stock format, one soup | 0.211 | 0.431 |
| Stock format, one real expert | 0.211 | 0.431 |
| Stock format, four soups | 0.215 | 0.441 |
| Stock format, four aligned soups | 0.215 | 0.441 |
| Stock format, four real experts | 0.215 | 0.442 |

## Gemma 4 26B A4B: how much a task score moved when the arm was rebuilt from a second set of calibration prompts, in correct items and, in brackets, in points of the task score.

| Arm | Removed | math | code | short QA | classification |
|---|---|---|---|---|---|
| Standard pruning | 50% | 6 (6) | 0 (0) | 2 (4) | 1 (2) |
| Standard pruning | 75% | 14 (14) | 0 (0) | 1 (2) | 12 (24) |
| Answer nothing | 50% | 4 (4) | 1 (2) | 3 (6) | 7 (14) |
| Answer nothing | 75% | 1 (1) | 0 (0) | 0 (0) | 0 (0) |
| Four aligned soups | 50% | 3 (3) | 4 (8) | 15 (30) | 0 (0) |
| Four aligned soups | 75% | 1 (1) | 0 (0) | 0 (0) | 14 (28) |

## Qwen3.5-35B-A3B, full-precision against 4-bit weights: how many expert pairs, out of 1,305,600 in all layers, have output cosines at or above each level, measured on the probe tokens.

| Measure | Level | Full precision | 4-bit |
|---|---|---|---|
| All pairs, outputs | 0.1 or more | 5,547 | 5,396 |
| All pairs, outputs | 0.2 or more | 599 | 560 |
| All pairs, outputs | 0.5 or more | 1 | 1 |
| Mean output removed | 0.1 or more | 915 | 874 |
| Mean output removed | 0.2 or more | 56 | 56 |
| Mean output removed | 0.5 or more | 0 | 0 |
| All pairs, outputs | largest cosine | 0.521 | 0.517 |
| Expert weights | cosine of two experts | 0.0017 | 0.0017 |
