# Tables of the draft

Written by `analysis/tables_gen.py` from `results/numbers.json`; do not edit.

## [Summary table: question, result, evidence, section.]

| Question | Result | Evidence | Section |
|---|---|---|---|
| Are the experts of a layer alike in their weights? | No. The cosine of two experts' weights is 0.002 on Qwen, 0.002 on Gemma and 0.013 on Nemotron. | measured | 3 |
| Do the experts compute alike things? | No on Qwen (0.05% of pairs reach 0.2) and Nemotron (0.00%). On Gemma 27% do, 0.17% once the shared component is removed. | measured | 3 |
| Does an averaged router row, the mean of the rows of the experts it replaces, attract tokens? | No on Qwen (0.00%) and Nemotron (0.03%). Yes on Gemma (95.9%). | measured | 4 |
| Does a soup that receives tokens help on Qwen and Nemotron? | No. At 50% removed no soup is more than 4 points from answer nothing in any family on Qwen, and 5 on Nemotron. | design items, one build | 5 |
| Does the error layer by layer, how far a layer's output moves from the full model's, predict generated answers? | Not here. At 50% removed answer nothing has the lower layer error (0.285 against 0.427), yet their answers do not differ by 8 points. Layer error was not measured at 75%, where standard pruning has the better answers. | design items, one build | 5 |
| Does a merged expert behind its own row beat a zero expert on Gemma? | No. The two are within 6 points in every family. | intervention | 6 |
| Does it matter where the removed experts' gate weight goes, on Gemma? | Yes, on classification. Dropping it (answer nothing) scores 31 of 50; an empty slot and standard pruning score 39 and 39. | design items, one build | 6 |
| Do aligned soups lead answer nothing or standard pruning on Gemma? | Against answer nothing, two leads hold on both draws: short answers at 50% removed and math at 75% removed; against standard pruning, none does. Classification does not (40 against 31, then 40 against 38). | design items, two draws | 6 |
| Is one build per method stable? | No. A family score moved by up to 30 points between two calibration draws. | design items, two draws | 6 |

*The short answers: each question the report asks, its result, and the kind of evidence behind it. Design items are the 250 items the protocol set aside to choose settings, not held-out items. A draw is a set of 96 calibration prompts from which the arms are built.*

## [Table: the three models, with MoE layers, experts per layer, experts used per token, shared expert and router score.]

| Model | MoE layers | Experts per layer | Used per token | Shared expert | Router score |
|---|---|---|---|---|---|
| Qwen3.5-35B-A3B | 40 | 256 | 8 | one | softmax over all experts |
| Gemma 4 26B A4B | 30 | 128 | 8 | none, a dense block beside the experts | softmax over the selected experts |
| Nemotron 3.5 Lightning 30B A3B | 23 of 52 layers | 128 | 6 | one | sigmoid plus a bias |

*The three models: how many layers are MoE layers, how many routed experts each holds, how many a token uses, and how the router scores the experts.*

## [Table: the four task families, with their items and scoring.]

| Family | Items | Scoring | No-model baseline |
|---|---|---|---|
| Grade-school math problems | 100 | exact final answer | 0 |
| Python tasks | 50 | the code runs against tests in a sandbox | 0 |
| Short-answer questions | 50 | exact match | 0 |
| Classification items | 50 | accuracy | 11 |
| All four | 250 |  |  |

*The four task families: items per family and how an answer is scored. All items are design items. The last column is the score of an answer that uses no model: an empty answer for math, code and short QA, and, for classification, the most common label among the items the protocol set aside for validation (World), given to every design item.*

## [Table: per model, the weight cosine, the share of output energy in the mean output, and the pairs at 0.2 or more and at 0.5 or more, raw and with the mean output removed.]

| Model | Weight cosine | Mean output | 0.2 or more, raw | 0.2 or more, mean removed | 0.5 or more, raw | 0.5 or more, mean removed |
|---|---|---|---|---|---|---|
| Qwen | 0.002 | 0.8% | 599 (0.05%) | 56 (<0.01%) | 1 (<0.01%) | 0 (0%) |
| Nemotron | 0.013 | 2.2% | 0 (0%) | 8 (<0.01%) | 0 (0%) | 0 (0%) |
| Gemma 4 | 0.002 | 12.0% | 66,400 (27.23%) | 404 (0.17%) | 61 (0.03%) | 39 (0.02%) |
| Qwen, 4-bit weights | 0.002 | 0.8% | 560 (0.04%) | 56 (<0.01%) | 1 (<0.01%) | 0 (0%) |

*How alike the experts of a layer are, per model. Weight cosine: how closely the weights of two experts point the same way (0 is unrelated, 1 is the same). Mean output: the share of the experts' output that is the output all of them share. The last four columns count the expert pairs, among all pairs in all MoE layers (Qwen has 1,305,600), whose outputs have a cosine of at least 0.2 or 0.5, first as measured and then after the shared output is removed.*

## [Table: per model, the share of probe tokens that pick the averaged row and the share that pick a member of it.]

| Model | Pick the averaged row | Pick a member |
|---|---|---|
| Qwen | 0.00% | 88.30% |
| Nemotron | 0.03% | 97.24% |
| Gemma 4 | 95.87% | 97.99% |

*Does the merged expert get used? One-soup arm, stock format, half the experts removed. First column: the share of probe tokens whose router picks the averaged router row. Second column: the share of probe tokens whose router, in the full model, picks at least one of the experts that went into the soup.*

## [Table: correct items per task for the full model, standard pruning, answer nothing, one soup, four soups, four aligned soups, and TIES, at 50% and 75% removed.]

| Removed | Arm | math (of 100) | code (of 50) | short QA (of 50) | classification (of 50) |
|---|---|---|---|---|---|
| 50% | Full model | 98 | 41 | 37 | 41 |
| 50% | Standard pruning | 97 | 39 | 32 | 40 |
| 50% | Answer nothing | 97 | 40 | 34 | 42 |
| 50% | One soup | 96 | 39 | 35 | 43 |
| 50% | Four soups | 95 | 40 | 32 | 41 |
| 50% | Four aligned soups | 95 | 40 | 33 | 41 |
| 50% | TIES | 0 ▼ | 0 ▼ | 0 ▼ | 0 ▼ |
| 75% | Full model | 98 | 41 | 37 | 41 |
| 75% | Standard pruning | 94 | 30 | 28 | 40 ▲ |
| 75% | Answer nothing | 91 | 30 | 26 | 31 |
| 75% | One soup | not run | not run | not run | not run |
| 75% | Four soups | 92 | 27 | 26 | 31 |
| 75% | Four aligned soups | 93 | 27 | 26 | 33 |
| 75% | TIES | 2 ▼ | 0 ▼ | 0 ▼ | 0 ▼ |

*Qwen3.5-35B-A3B, correct items per task, one build per arm, 250 design items. Answering nothing at all scores as in the table of the task families. ▲: at least 8 points above answer nothing on the same task, at the same share removed; ▼: at least 8 points below; no mark: within 8 points. Each arm was built once per draw on the design items. The 8 points are a rule of the protocol, not a confidence interval.*

## [Table: Nemotron scores at 50% and 75% removed for the full model, standard pruning, answer nothing, one soup and four aligned soups.]

| Removed | Arm | math (of 100) | code (of 50) | short QA (of 50) | classification (of 50) |
|---|---|---|---|---|---|
| 50% | Full model | 99 | 40 | 43 | 38 |
| 50% | Standard pruning | 91 | 27 | 39 | 39 |
| 50% | Answer nothing | 87 | 29 | 36 | 40 |
| 50% | One soup | 86 | 30 | 36 | 40 |
| 50% | Four aligned soups | 92 | 28 | 37 | 39 |
| 75% | Full model | 99 | 40 | 43 | 38 |
| 75% | Standard pruning | 64 | 9 | 28 ▲ | 27 |
| 75% | Answer nothing | 59 | 11 | 24 | 24 |
| 75% | One soup | 58 | 10 | 24 | 24 |
| 75% | Four aligned soups | 66 | 11 | 27 | 26 |

*Nemotron 3.5 Lightning 30B A3B, correct items per task, one build per arm, 250 design items. Answering nothing at all scores as in the table of the task families. ▲: at least 8 points above answer nothing on the same task, at the same share removed; ▼: at least 8 points below; no mark: within 8 points. Each arm was built once per draw on the design items. The 8 points are a rule of the protocol, not a confidence interval.*

## [Table: Gemma scores at 50% and 75% removed, every arm, both draws.]

| Removed | Arm | Draw | math (of 100) | code (of 50) | short QA (of 50) | classification (of 50) |
|---|---|---|---|---|---|---|
| none | Full model | - | 98 | 45 | 16 | 41 |
| 50% | Standard pruning | 1 | 87 | 25 | 15 ▲ | 39 ▲ |
| 50% | Standard pruning | 2 | 93 | 25 | 17 ▲ | 38 |
| 50% | Answer nothing | 1 | 88 | 23 | 4 | 31 |
| 50% | Answer nothing | 2 | 92 | 24 | 1 | 38 |
| 50% | One soup | 1 | 86 | 22 | 0 ▼ | 28 |
| 50% | Four aligned soups | 1 | 92 | 26 | 20 ▲ | 40 ▲ |
| 50% | Four aligned soups | 2 | 95 | 22 | 5 ▲ | 40 |
| 50% | Merged soup behind its own row | 1 | 89 | 25 | 9 ▲ | 39 ▲ |
| 50% | Real expert behind the row | 1 | 1 ▼ | 0 ▼ | 0 ▼ | 0 ▼ |
| 50% | Zero expert behind the row | 1 | 90 | 22 | 10 ▲ | 39 ▲ |
| 75% | Standard pruning | 1 | 15 ▲ | 0 | 2 | 10 ▲ |
| 75% | Standard pruning | 2 | 29 ▲ | 0 | 1 | 22 ▲ |
| 75% | Answer nothing | 1 | 1 | 0 | 0 | 2 |
| 75% | Answer nothing | 2 | 0 | 0 | 0 | 2 |
| 75% | One soup | 1 | 1 | 0 | 0 | 2 |
| 75% | Four aligned soups | 1 | 11 ▲ | 0 | 0 | 16 ▲ |
| 75% | Four aligned soups | 2 | 10 ▲ | 0 | 0 | 2 |

*Gemma 4 26B A4B, correct items per task, 250 design items. Draw 1 and draw 2 are two sets of 96 calibration prompts; only standard pruning, answer nothing and the four aligned soups were rebuilt on draw 2. Answering nothing at all scores as in the table of the task families. ▲: at least 8 points above answer nothing on the same task, at the same share removed and the same draw; ▼: at least 8 points below; no mark: within 8 points. Each arm was built once per draw on the design items. The 8 points are a rule of the protocol, not a confidence interval.*

## [Table: the three ways to handle the gate weight, side by side.]

| Arm | The removed experts' gate weight is | math (of 100) | code (of 50) | short QA (of 50) | classification (of 50) |
|---|---|---|---|---|---|
| Answer nothing | dropped | 88 | 23 | 4 | 31 |
| Zero expert behind the new row | sent to an empty slot | 90 | 22 | 10 | 39 |
| Standard pruning | shared out over the kept experts | 87 | 25 | 15 | 39 |

*Gemma 4 26B A4B, 50% removed, first calibration draw, correct items per task. The removed experts carry 43.1% of the gate weight (their share of each token's output) on the calibration tokens. The second column says where that share goes in each treatment.*
