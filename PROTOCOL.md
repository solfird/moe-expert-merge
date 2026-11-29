# PROTOCOL: ugly vegetables can still make good soup

Version 1, 2026-11-19. Written before any model run of this study.
Changes after the commit of this file go in the section "Amendments" as dated entries, each with the reason and what had been seen at the time. The text above that section is never edited.

Status of the review: not yet reviewed by a second model. No scored run before that review is answered (section 9).

## 0. Terms

- **Expert, router, top-k.** In each layer of the model a router scores 256 experts for each token and the 8 best ones run. Their outputs are added with weights called gates.
- **Kept set.** The experts of a layer that a pruning rule keeps. The other experts are the **removed** experts.
- **Soup.** A new expert whose weights are a merge of removed experts. The kept experts are not changed.
- **Fold.** A removed expert is merged into its nearest kept expert, which changes that kept expert.
- **Constant.** A removed expert is replaced by a fixed vector, its mean output on calibration tokens (MoNE, arXiv 2507.00390).
- **Calibration draw.** One sample of prompts on which router and expert statistics are collected. It decides the kept set and the merge weights.
- **Stock format.** A checkpoint with N experts and N router rows per layer that transformers and MLX-LM load with no custom code.
- **Redirect format.** The original router with all 256 rows is kept. A token that selects a removed expert is served by its replacement. It needs a custom forward pass.

## 1. Claim and refutation

**Hypothesis H1 (the claim).** At an equal number of experts, a model that reuses the removed experts as soups keeps more quality on generated output than a model that deletes them.

**Refuted if**, on the test set, the soup arm selected on the validation set does not beat the best pruning arm by more than the smallest visible difference (section 6), at 25% and at 50% of experts removed. If the soup wins at one rate only, the claim is reported for that rate only.

**Hypothesis H2 (confirmation of published work).** Folding removed experts into kept experts scores under pruning with the same kept set at 50% removed (REAP, arXiv 2510.13999; arXiv 2611.12240).

**Hypothesis H3 (measured cause).** In each layer, the difference between an expert and the mean expert is of the same size as the expert itself, and two such differences agree in sign on about half of their entries. If H3 holds, methods that assume small, partly aligned differences (TIES, DARE, task arithmetic) have nothing to work with. H3 is a measurement on weights. It needs no generated output.

**Reproduction target R1 (Amazon, HOPE, arXiv 2609.18916).** Two measures:
- (a) the diagonal of the pairwise matrix F ranks the experts as the REAP score does (Amazon: Spearman 0.988, pooled over layers, on Qwen3.5-122B);
- (b) F shows block structure that changes with the layer.
The order of HOPE against REAP on our tasks is reported with its interval and has no pass rule. Reason: at 50% removed, Amazon's own tables give +0.16 points on the Tulu suite and the whole advantage on SWE-Bench Pro, which this study does not run (see `notes/2609.18916-hope.md`).

**Outside the scope, stated once here:** SWE-Bench Pro and other agentic benchmarks, any training of the router or of the experts, models other than the one in section 5, and the comparison with quantization at equal memory. The last two belong to stage 2 and need an amendment before any run.

## 2. Item sets

Source of truth for what earlier studies touched: `notes/item-provenance.md` and `notes/item-provenance.json`, written by `tools/item_provenance.py` from the record files of the three earlier folders. An item is **clean** when no earlier run touched it in any role.

Four roles. An item has one role for the whole study.

| Role | Use | May use touched items |
|---|---|---|
| Calibration | statistics for the kept set, the constants and the merge weights | no |
| Design | timing run, noise pilot, choice of operator settings | yes |
| Validation | comparison of all arms, selection of one soup arm per rate | no |
| Test | the gate on H1, used once | no |

### 2.1 Evaluation items

Positions are those of `notes/item-provenance.md` (native row, or position after `shuffle(seed=0)`, as stated there for each dataset). Design items come from touched ranges where they exist. Validation and test items are drawn once from the clean ranges by `tools/draw_items.py` with seed 20261119, validation first, then test, with no replacement. The script writes `items/<family>.<role>.json` with the ids, and the files are committed before the first scored run.

| Family | Dataset (split) | Metric | Calibration domain | Design | Validation | Test | Clean pool |
|---|---|---|---|---|---|---|---|
| Summary | abisee/cnn_dailymail 3.0.0 (test) | jury | unseen | rows 0-49 | 100 | 150 | rows 1900-11489 |
| Math | openai/gsm8k main (test) | exact match | seen | rows 0-99 | 200 | 400 | rows 200-1318 |
| Code | google-research-datasets/mbpp full | tests pass | seen | 50 touched ids | 150 | 250 | 474 clean ids |
| Short QA | rajpurkar/squad (validation) | exact match and F1 | unseen | positions 0-49 | 100 | 200 | positions 900-10569 |
| Classification | fancyzhx/ag_news (test) | accuracy | unseen | positions 0-49 | 100 | 200 | positions 900-7599 |

Rules for the draw:
- SQuAD: a clean position whose passage is also the passage of a touched position is excluded before the draw. The script reports how many.
- Within a family, validation and test items with the same passage or article are excluded (same check).
- MBPP: the 474 clean ids are positions in the four joined splits, as in the provenance table.
- The XSum, SummEval, emotion and synthetic arithmetic items of earlier reports are not used.

Known limits of the provenance, carried into the report: dataset revisions were not recorded by earlier runs; runs that left no record are invisible; 1,000 MRQA training rows have unknown ids (MRQA is not used here).

### 2.2 Calibration items

One calibration mix for every arm. Three sources, equal shares:

| Source | Pool | Domain |
|---|---|---|
| theblackcat102/evol-codealpaca-v1 (train) | all rows | code |
| openai/gsm8k main (train) | the 5,393 clean ids | math |
| databricks/databricks-dolly-15k (train, no-context filter) | the 8,964 clean ids | general instructions |

- Five calibration draws, D1 to D5. The draws are disjoint. Drawn once by `tools/draw_items.py` with the same seed and committed.
- Each draw: 384 prompts (128 per source). For each prompt the full model generates up to 256 new tokens with greedy decoding, and statistics are collected on the prompt and the generated tokens. This follows the HOPE paper, which calibrates on generated text. The released `hope calibrate` runs the prompt only; we name this difference in the report.
- The size (384 prompts, 256 tokens) is provisional. It is fixed by amendment A1 after the timing run and before the noise pilot. It is the same for every arm.
- "Seen" in section 2.1 means the calibration mix contains the same kind of task (code, math). "Unseen" means it does not (news summaries, extractive QA, topic classification).

## 3. Baselines

Every results table carries these rows, on the same items, through the same code path. They run first.

| Row | What it is |
|---|---|
| Full | The unchanged model, same 4-bit conversion as every arm |
| Identity | The full model passed through the soup tool with every expert in its own group. Its answers must be identical to Full (invariant I1) |
| P-random | Random kept set of the same size, 5 seeds |
| No-model | Summary: the first three sentences of the article. Classification: the majority label of the validation labels. Math, code, QA: empty answer (score 0, shown) |

## 4. Metrics

| Metric | Used for | Validated by | Not valid for |
|---|---|---|---|
| Jury score, three judges of three vendors, majority vote, rubric of TR 2026-02 (`jury.py`) | Summary | TR 2026-02, link to human labels through `humanref.py` (SummEval and XSum faithfulness items) | no other family |
| Exact match on the final number | Math | standard for GSM8K | |
| Tests pass (the item's own assertions, run in a sandbox with a time limit) | Code | standard for MBPP | |
| Exact match and token F1 | Short QA | standard for SQuAD | |
| Accuracy | Classification | standard | |
| Format failures: empty answer, answer cut at the token limit, repeated text, unparseable answer | every family, reported next to the score | counted by rule, no judge | never used as a score |

Ruled out:
- ROUGE-L for summaries. TR 2026-02 showed it stays at 94 to 97% of the full score while judged quality falls to 8 to 48%.
- Perplexity and multiple-choice accuracy as evidence. arXiv 2610.41366 reports that a replacement that keeps 92 to 97% of multiple-choice accuracy keeps 5 to 65% of GSM8K and 0 to 17% of code.

Judges: none from the vendor of the model under test (Alibaba) and none from the vendor of the assistant that writes the code and the text. The three judges and their versions are fixed by amendment A1, with the cost for the planned number of judgments. Jury spend needs Julien's approval before the first judged run.

One name, one measure: a row label in a table always means the same metric on the same items. Decoding is greedy for every generated answer, with one fixed token limit per family (design run, amendment A1).

## 5. Arms

### 5.1 Fixed for every arm

| Factor | Value |
|---|---|
| Model | Qwen/Qwen3.5-35B-A3B, text weights, 40 layers, 256 experts per layer, top-8, one shared expert |
| Shared expert, attention, embeddings | unchanged |
| Rates | 25% removed (192 experts left) and 50% removed (128 left), the same count in every layer |
| Top-k | 8 |
| Weights for the merge | full precision (bf16), merged layer by layer |
| Evaluation precision | MLX 4-bit, one conversion recipe for every arm |
| Calibration | section 2.2, same draw gives the kept set and the merge weights |
| Statistics | collected on the 4-bit model with the taps of `adapters.py` |
| Gate rule, stock format | top-k over the rows that exist, gates normalized as the model was trained |
| Gate rule, redirect format | top-k over the 256 original rows, gates as the original router gives them |

The trained gate rule of Qwen3.5 (top-k gates sum to 1, from the HOPE note on transformers 5.2.0) is confirmed in the model code before the first run (invariant I6). arXiv 2610.41366 measures a cost of 0.8 to 8.5 points when survivors' gates are scaled against the way the router was trained.

Statistics from a 4-bit model are a named deviation from Amazon's setup. A full-precision forward pass does not fit in 48 GB.

### 5.2 Family A: stock format (the model you can download)

| Arm | Kept set | Removed experts | Router | Differs from |
|---|---|---|---|---|
| P-freq | N most selected | deleted | rows deleted | P-REAP: rule |
| P-REAP | N best by REAP score | deleted | rows deleted | reference |
| P-HOPE | N by HOPE's pairwise program | deleted | rows deleted | P-REAP: rule |
| M-fold | P-REAP kept set | each folded into its nearest kept expert (cosine of mean outputs), uniform average | rows deleted | P-REAP: fate |
| S1-avg | N-1 best by REAP | all merged into 1 soup, uniform average | 1 new row | P-REAP: the last slot |
| S4-avg | N-4 best by REAP | split into 4 groups by clustering of mean outputs (average linkage), each group a soup, uniform average | 4 new rows | S1-avg: number of soups |
| S4-sal | as S4-avg | as S4-avg, average weighted by REAP score | 4 new rows | S4-avg: weights |
| S4-TA, S4-TIES, S4-DARE | as S4-avg | as S4-avg, operator applied to the differences from the group's mean expert | 4 new rows | S4-avg: operator |

- New router row of a soup: the mean of its members' rows, weighted by how often each member was selected.
- Equal budget: every family A arm has N experts and N rows per layer.
- Operator settings (TIES density, DARE drop rate, scale): three settings per operator, chosen on the design items only, fixed before validation.
- A Fisher-weighted average (the best base rule in D2-MoE, arXiv 2502.17298, Table 5) needs gradients through the model. It is added as S4-fisher only if the timing run shows the gradient pass fits the laptop, by amendment A1.

### 5.3 Family B: redirect format (the exact comparison)

| Arm | Kept set | A token that selects a removed expert gets | Differs from |
|---|---|---|---|
| B-zero | P-REAP kept set | nothing for that slot | reference |
| B-const | same | the removed expert's constant | B-zero: answer |
| B-soup1 | same, minus 1 | the single soup, with the sum of the selected members' gates | B-zero: answer |
| B-soup4 | same, minus 4 | the soup of the member's group, same gate rule | B-soup1: number of soups |
| B-cluster | none | all experts clustered into N groups (HC-SMoE, arXiv 2410.08589), each group a uniform average | the published naive merge |

- Family B answers the question with no router damage. The gap between B-soup4 and S4-avg is the cost of the stock format.
- The "tilted" constant of arXiv 2610.41366 (a constant plus a small map of the input) needs its own fitting data. It is left to stage 2.

### 5.4 Order of runs and what is dropped first

1. Baselines (section 3).
2. Experiment 1, pruning: P-freq, P-REAP, P-HOPE, and R1.
3. Experiment 2, naive merging: M-fold, B-cluster, and H3.
4. Experiment 3, soups: S1-avg, S4-avg, B-zero, B-const, B-soup1, B-soup4.
5. Experiment 4, recipes: S4-sal, S4-TA, S4-TIES, S4-DARE.
6. The gate on the test set.

The timing run measures the time for one build and one evaluation. If the full plan does not fit, arms are dropped by amendment A1, before any scored run, in this order: S4-DARE, S4-TA, S4-TIES, S4-sal, then family B at 25%. H1, H2, H3 and R1 do not depend on the dropped arms.

## 6. Noise

- What varies between two runs of one arm: the calibration draw, and the random mask of S4-DARE. Decoding is greedy, the solver of HOPE has no seed.
- Every arm runs on the five draws D1 to D5. P-random runs on five seeds. The number is fixed now. No draw is added after a result is seen.
- Noise pilot, on the design items only, before validation: P-REAP at 50% on D1 and D2, and Full twice. It gives the spread between draws and confirms that Full is identical to itself.
- Smallest visible difference, per family and for the mean: two times the standard deviation between draws, divided by the square root of five. It is written in amendment A1 before the validation runs.
- A difference under that size is reported as "not visible in this design". It is never reported as "no effect".
- The jury is a second source of noise. Each summary is judged once by each judge. The same summaries of Full, judged twice on the design items, give the jury's own spread (amendment A1).

## 7. Analysis

Fixed now.

- **Unit.** For an arm and a draw, the score of each family on the fixed items. Scores are shown per family. The mean over the three generative families (Summary, Math, Code) is the primary measure. Short QA and Classification are shown and are not in the primary measure: TR 2026-02 found they hold under expert removal, so they would dilute the question.
- **Kept score.** The arm's score divided by the score of Full on the same items, shown next to the raw scores, never alone.
- **Comparison of two arms.** Paired by draw (D1 against D1) and by item. Reported as the mean difference with a 95% interval from a paired bootstrap over items (10,000 resamples, seed 0) nested in draws, and the number of draws out of five where the first arm is ahead.
- **Selection.** On the validation set, for each rate, the soup arm of family A with the best primary measure is selected. Ties go to the arm with fewer soups.
- **Gate, on the test set, once.** For each rate: selected soup arm against the best pruning arm of the validation set (P-freq, P-REAP or P-HOPE). One-sided exact sign-flip test on the five paired draw differences of the primary measure, alpha 0.05.
- **Two rates, fixed order.** 50% is tested first, since the published differences are largest there. 25% is tested only if 50% passes. This fixed order keeps the error rate at 0.05 over the two tests with no split of alpha. A split would make the gate impossible to pass: with five draws the smallest possible p value is 1/32 = 0.031, which is above 0.025.
- **What a pass needs.** The test passes only when the soup arm is ahead on all five draws. The report states this.
- **Decision.** H1 is supported at a rate if the test passes, the mean difference is larger than the smallest visible difference, and the lower bound of its 95% interval is above zero. Otherwise H1 is not supported at that rate.
- **Everything else** (H2, the cost of the stock format, the recipes, HOPE against REAP, B-const against B-soup) is reported with intervals on the validation set and has no gate.
- **H3 and R1** are computed on weights and statistics for each of the five draws and reported with their range.

## 8. Leakage audit

Run before any scored run, by `tools/leakage_audit.py`, results committed.

- Word-window overlap (windows of 10 words) between the calibration prompts of D1 to D5 and every validation and test item, with prompt templates and instructions removed: problem text against problem text, article against article.
- The same audit between Evol-CodeAlpaca rows and the MBPP items, since both are code instructions.
- The audit reports counts and shows the matches. A match that is only shared template text is a defect of the audit and is fixed, not reported.
- An item that overlaps is removed from validation or test and replaced by the next item of the draw. The replacement is logged.
- Limit, stated in the report: the pretraining data of the model cannot be audited. GSM8K, MBPP, SQuAD, AG News and CNN/DailyMail are public and old. This affects every arm in the same way and does not bias a comparison between arms.

## 9. Number provenance and review

- `tools/make_tables.py` prints every table and every count of the report from the per-item record files. It is written before any results text. No number is typed.
- Each run writes a record file (one line per item: arm, rate, draw, item id, output, score, format flags) and a metadata file (model revision, dataset revisions, library versions, git commit, calibration draw). Dataset revisions are recorded this time.
- Checkpoints are built, scored and deleted. The plan file of a checkpoint (kept set, groups, weights, settings) is kept, so that any checkpoint can be rebuilt.
- This protocol is reviewed by a model of another vendor (skill `second-model-review`) with one question: which confound, baseline or invalid measure is missing? Findings and answers are committed as `reviews/protocol-v1.md`. Accepted findings enter as amendments.
- Hypothesis entries go in `HYPOTHESES.md`, one per job, with "holds if" and "fails if" written before the job. Numbers are unique (`grep -n "^## H"` before a new one). H1 to H3 are taken by this file.

## 10. Invariants

A run that breaks one is not a result.

| Id | Check | Must hold |
|---|---|---|
| I1 | Identity against Full, all baseline items | 0 answers differ |
| I2 | Full against Full, design items | 0 answers differ |
| I3 | Expert count and router rows per layer in a family A checkpoint | equal to N in 40 of 40 layers |
| I4 | A family A checkpoint loads in transformers and in MLX-LM with no custom code | yes, every arm, once per rate |
| I5 | Items shared between two roles | 0 |
| I6 | Top-k gates of the full model sum to 1 on 1,000 tokens | yes, within float error |
| I7 | Kept experts of soup arms and family B arms, compared bit by bit with the full model | identical |
| I8 | B-zero with an empty removed set equals Full | 0 answers differ |
| I9 | Unit tests of each operator (average of one expert returns it; TIES and DARE at full density with scale 1 on one expert return it) | pass |
| I10 | Published pruned checkpoints of Qwen3-30B (Cerebras REAP, Samsung REAM), design items | scored once as a check of the harness, reported, no pass rule |

## 11. Pre-mortem

- **If the soup wins, what else could explain it?** A router row that collects the traffic of many removed experts could help as a default route, whatever weights sit behind it. Two controls are in the design. P-REAP fills the same slot with the next expert of the ranking, so S1-avg against P-REAP changes only what the slot holds. B-const against B-soup shows whether merged weights add anything over a constant.
- **If the soup loses, what would a skeptic say was broken?** The statistics came from a 4-bit model, or the new router row was badly built. Family B removes the router row from the question. The fallback of one rented 80 GB GPU session for full-precision statistics needs Julien's approval and an amendment.
- **What does a reader of the abstract ask first?** Does 4-bit quantization of the full model beat this at equal memory? It is stage 2 and the report says so in its scope.
- **Which number would I type by hand?** The Spearman value next to Amazon's 0.988, and "k of 5 draws". Both come from `make_tables.py`.

## 12. What this study does not show

- It tests one model. A second model is stage 2.
- Its tasks are short. Long agentic tasks, where HOPE reports its gain, are not measured.
- All arms are evaluated in 4 bits. An interaction between the merge and the quantization is possible and is not separated.
- No arm is trained. A short training could change the order of the arms (SlimQwen, arXiv 2605.08738, finds that long training erases the differences).

## Amendments

Where an amendment and the text above disagree, the amendment rules.

### A0, 2026-11-19: answers to the review of version 1

**What had been seen:** nothing. No model run, no item drawn. The review is in `reviews/protocol-v1.md` (two models of two other vendors, 35 findings, 30 accepted, 4 accepted in part, 1 refused).

**A0.1 Words.** "Refuted" becomes "not supported by this design" everywhere. "Unseen" becomes "not sampled as a calibration domain", and the Dolly category counts of each draw are reported. The sentence of section 8 that says pretraining contamination does not bias a comparison is withdrawn: pruning and merging can keep memorized material differently, and conclusions hold for these benchmarks only.

**A0.2 Arms (replaces the tables of 5.2 and 5.3).**

Family A, stock format, N experts and N rows per layer:

| Arm | Kept originals | Behind each new row | Differs from |
|---|---|---|---|
| P-freq, P-REAP, P-HOPE | N by each rule | no new row | each other: rule |
| M-fold | P-REAP set | no new row; each removed expert averaged into its nearest kept expert | P-REAP: fate |
| S1-avg | N-1 by REAP | 1 soup of all removed experts, uniform average | S1-rep: weights |
| S1-rep | N-1 by REAP | the removed expert with the best REAP score, unchanged | S1-avg: weights |
| S4-avg | N-4 by REAP | 4 soups, groups by clustering, uniform average | S4-rep: weights; S4-rand: groups |
| S4-rep | N-4 by REAP | in each group, the member with the best REAP score, unchanged | S4-avg: weights |
| S4-rand | N-4 by REAP | 4 soups, random groups of equal size (seed = draw number), uniform average | S4-avg: groups |
| S4-sal | N-4 by REAP | as S4-avg, average weighted by REAP score | S4-avg: weights of the average |
| S4-align | N-4 by REAP | as S4-avg, after the hidden units of each member are matched to those of the group's best member | S4-avg: alignment |
| S4-TIES | N-4 by REAP | as S4-avg, TIES on the differences from the group mean | S4-avg: operator |

- S1-rep and S4-rep use the same new router rows as S1-avg and S4-avg. They are the control for "a win that comes from routing".
- S4-TA and S4-DARE are removed. The differences from a group mean sum to zero, so task arithmetic returns the mean, and DARE returns the mean plus noise.
- S1-avg against P-REAP is the equal-budget trade (the N-th expert against a soup). It is reported as such, not as a change of one factor.

Family B, redirect format, the same N kept originals in every arm (P-REAP set), replacements added on top:

| Arm | A token that selects a removed expert gets |
|---|---|
| B-zero | nothing for that slot |
| B-const | the removed expert's constant |
| B-rep4 | the best member of its group, unchanged (groups of S4-avg, built on the removed set) |
| B-soup1 | the single soup of all removed experts |
| B-soup4 | the soup of its group |
| B-cluster | published naive merge: all 256 experts clustered into N groups, uniform average (no kept set) |

- Family B arms hold N + k experts in memory. They are not equal-budget. They answer the question with the original router.
- The difference between B-soup4 and S4-avg is "the effect of this stock construction against redirection". It includes 4 fewer kept originals.

Drop order if the timing run requires it: S4-TIES, S4-sal, S4-align, S4-rand, then family B at 25%. S1-rep and S4-rep are never dropped.

**A0.3 Build rules.**
- All sums, averages, norms and statistics accumulate in float32. Storage is bf16, then MLX 4-bit.
- Environment: Apple Silicon, MLX and MLX-LM at pinned versions. Weights are read from the full-precision safetensors layer by layer, merged, written as a transformers checkpoint, converted with one fixed MLX-LM recipe. Statistics come from the taps of `adapters.py`.
- Kept experts are copied in packed 4-bit form from the conversion of the full model. Only new experts are quantized. Invariant I7 compares packed weights, scales and biases.
- Similarity between experts: every expert of a layer is run on one shared probe of 2,048 hidden states sampled from the draw's calibration tokens at that layer. Similarity is the cosine of the outputs on the probe, averaged over tokens. Clustering: average linkage on that similarity, cut at 4 groups; ties broken by the lower expert index.
- Fold: each removed expert goes to the kept expert with the highest similarity. A kept expert and all the experts folded into it are averaged in one step, not one after the other.
- Alignment (S4-align): hidden units of a member are matched to those of the group's best member by the correlation of their activations on the probe (Hungarian assignment), then averaged.
- TIES: base = group mean, trim to the top 20% of entries by magnitude per member, majority sign, mean of the agreeing entries, scale 1. Two other settings (trim 10% and 50%) are tried on design items only.
- New router row: direction of the mean of the members' rows weighted by selection frequency, norm set to the weighted mean norm of the members. An expert never selected has weight zero. The soup's share of traffic against the summed share of its members is reported for every layer.
- Constant (B-const): mean output of the removed expert over the calibration tokens that selected it. An expert never selected gets the zero vector.
- Persisted with every build: kept set, groups, weights, masks or their seed, solver status and settings, quantization settings, prompt templates, parser version, raw judge responses. One checkpoint per arm type is built twice and must give identical file hashes.

**A0.4 Checks before any scored run (extends section 10).**
- I6 becomes: on fixed hidden states of 4 layers, the MLX forward pass and a slow reference written from the vendor's transformers code agree on the selected experts, on each gate, on the routed output and on the shared-expert output.
- I11: a slow reference of the redirect format and of the gate accumulation agrees with the fast one on the same hidden states.
- I12: a tiny model (2 layers, 8 experts) with hand-computed outputs passes through every arm type and gives the expected outputs in transformers and in MLX-LM, before quantization.
- I13: agreement of the top-8 experts between the bf16 and the 4-bit model on 100 calibration prompts, per layer. It is a reported diagnostic with no pass rule. A whole-model bf16 run needs disk offload on this machine; if it does not complete in the timing budget, the diagnostic runs on the first 8 layers.
- I4 is a load test only. Correctness comes from I6, I11 and I12.
- Code tests run in a container with no network, no secrets, read-only inputs, and limits on CPU time, memory, processes and output size. Expected results stay outside the container.
- Every text sent to a judge is data. Judges have no tools. Judging is blind to the arm and in random order.

**A0.5 Leakage audit (extends section 8).** The audit compares, across all roles including design: problem texts, reference answers, reference code and tests, and the calibration prompts with their generated completions. It adds a near-duplicate check on normalized text (lowercase, no punctuation, 10-word windows, threshold fixed in A1). MBPP items are recorded by `task_id`. A paraphrase of a test item in the calibration data cannot be ruled out; this is a stated limit.

**A0.6 Primary measure (replaces the "Unit" and "Kept score" lines of section 7).**
- Every family score is a share of items between 0 and 100. Summary: share of summaries accepted by the jury, where accepted means a majority "yes" on each of the three questions of `jury.py` (supported, condensed, covers). A missing or unparseable judgment is asked again once, then counted as "no". Math, Code: share of correct items. A format failure scores 0.
- Kept score of a family = 100 x arm score / Full score, on the same items.
- Primary measure = mean of the kept scores of Summary, Math and Code, for one build. Selection and the gate use it.
- Fixed secondary analysis: the primary measure in two parts, sampled as a calibration domain (Math, Code) and not sampled (Summary).

**A0.7 Inference (replaces the comparison, gate and decision lines of section 7, and the smallest visible difference of section 6).**
- **Scope.** Conclusions are about the five builds D1 to D5 of each arm, on new items of these benchmarks. Variation between calibration draws is described (five values, range, draws ahead) and is not tested. The report says so.
- **Statistic.** For two arms, the difference of the primary measure, averaged over the five builds.
- **Interval.** Bootstrap over items within each family (10,000 resamples, seed 0). One resample uses the same item indices for both arms and all five builds.
- **Gate, on the test set, once.** Selected soup arm against the best pruning arm of the validation set. One-sided paired permutation test over items: for each item, the outputs of the two arms are swapped or not, the same way in all five builds. Null hypothesis: for every item, the two arms' outputs are exchangeable. 10,000 permutations, seed 0, alpha 0.05.
- **Two rates, fixed order.** 50% first, then 25% only if 50% passes. A result at 25% alone cannot be claimed under this rule. The report says so.
- **Decision states.** "Positive": the test passes. "At least 2 points": the lower bound of the one-sided 95% interval is above 2. Otherwise "not supported by this design".
- **Meaningful difference, fixed now: 2 points of the primary measure.** Reason, the author's judgment: published single-run noise on comparable tables is 0.2 to 1.1 points, and a gain under 2 points does not pay for a non-standard build step.
- **Power.** Before the validation runs, `tools/gate_simulation.py` simulates the complete gate (selection, test, fixed order) under no difference and under a 2-point difference, with the item-level variances of the noise pilot. The false positive rate and the power go in A2. If the power for 2 points is under 80%, the report calls the study a pilot in its first paragraph.
- **Noise pilot.** Its two-draw spread is reported as an uncertain noise estimate. It sets no threshold.

**A0.8 Jury (extends section 4).** Repeat judgments on design items use a fixed mix: 20 summaries each of Full, P-REAP at 50% and S4-avg at 50%. No person grades (lab rule). The jury's link to human labels is the public sets of `humanref.py`, measured in TR 2026-02 on outputs of the full and the short-list models. Its validity on merged-expert outputs is assumed, and this is a stated limit.

**A0.9 H3 and R1 (replaces their wording in section 1).**
- H3 is a descriptive diagnostic with no causal claim. Per layer and per draw: (a) the norm of each expert's difference from the layer mean, divided by the norm of the expert; (b) the share of entries where two differences have the same sign, over all pairs; (c) the same two values after alignment of hidden units; (d) the cosine of expert outputs on the shared probe. Reported as distributions.
- R1 (a): Spearman rank agreement between the diagonal of F and the REAP score, per layer and pooled. R1 (b), block structure: exploratory figure, no statistic.

**A0.11 Item draw, 2026-11-19.**
What had been seen: the counts and the ids of a first draw by `tools/draw_items.py`, and its checks against the data. No model output. The first draw was not committed.
- **A touched text is a touched item.** An item whose normalized text (A0.5) equals the text of any item touched by an earlier study is touched, whatever its id. Reason: the first draw found 12 Dolly calibration prompts of 640 that earlier studies had used under another id space or as a duplicate text, and one MBPP validation item with the text of a touched item. The provenance file marks them clean because it works by id.
- The rule applies to every pool of sections 2.1 and 2.2, before the draw. The script reports how many items it removes from each pool.
- **Code design set:** the first 50 touched MBPP items in increasing `task_id`. Section 2.1 gave no rule.
- **CNN/DailyMail pool:** rows 1900 to 11489, as in the table of section 2.1. Rows 900 to 999 are also clean and stay unused.
- **Details the text above did not fix** (random generator per family, order of the walk, passage rule that also counts design items, text hashed per family, id conventions, Python version) are those recorded in `items/MANIFEST.json` of the committed draw.
- The draw is run again with these rules and the same seed. Its files are committed before any model run.
- **Sources read for touched texts** (11): CNN/DailyMail test, SummEval, GSM8K test and train, MBPP, HumanEval, SQuAD validation, AG News test and train, Dolly in both id spaces. Not read: XSum, emotion, DBpedia, 20 Newsgroups, Amazon polarity and MRQA. They share no text domain with a pool, and the MRQA ids are unknown.
- **Result of the second draw:** removed for a touched text: 69 CNN articles (all are SummEval articles), 2 MBPP items, 7 SQuAD items, 1 AG News item, 122 Dolly prompts, 0 in GSM8K and Evol-CodeAlpaca. The counts are in `items/MANIFEST.json`. This draw is the committed one.

**A0.12 Leakage rules, 2026-11-19.**
What had been seen: the first leakage audit of the committed items (`audits/leakage-2026-11-19.md`). No model output.
- **Finding.** No calibration item copies an evaluation item: the strongest calibration match is 6 shared windows, similarity 0.014, and the shared text is code idiom or an answer template. Inside the evaluation roles, 13 pairs of MBPP items are sibling tasks with the same reference code or wording (similarity 0.20 to 0.76), and two pairs of CNN articles report the same story.
- **Boilerplate.** A window is boilerplate when more than 1% of the items of one role and one family hold it, with a minimum of 2 items. The rule of section 8 as first applied (share of the whole role) recognized nothing.
- **Similarity** is the Jaccard similarity of the 10-word-window sets of two items, over all texts of an item (problem, reference answer, code, tests).
- **An overlapping pair** is a pair of items of two roles with similarity of 0.20 or more, or with 10 or more shared windows that are not boilerplate.
- **Replacement.** Calibration against any evaluation role: the calibration prompt is replaced. Design against validation or test: the validation or test item is replaced. Validation against test: the validation item is replaced. The replacement is the next accepted item of the same seeded draw. The audit runs again after the replacements, until no overlapping pair is left. Every replacement is logged in `items/MANIFEST.json`.
- Texts under 10 words hold no window. Exact duplicates of such texts are covered by invariant I5.
- This fixes the threshold that A0.5 left to A1.

**A0.13 Build details, 2026-11-19.**
What had been seen: the core library on a tiny random model (2 layers, 8 experts). No output of the study's model.
- **Trained gate rule of Qwen3.5, read in the vendor code** (transformers 5.2.0, `modeling_qwen3_5_moe.py`, lines 860 to 863): softmax over all experts, top-8, then the 8 values are divided by their sum. The rule has no switch.
- **Stock format** uses this rule on the N rows that exist. **Redirect format** uses it on the 256 original rows and does not renormalize afterward. In B-zero the gates that pointed to removed experts are lost, so the remaining gates sum to less than 1. B-zero therefore differs from P-REAP in the gate scale as well as in the format. The two are not compared as if one factor changed.
- **TIES sign.** The sign of an entry is the sign of the sum of the trimmed differences, as in the TIES paper and in mergekit 0.1.5 (`merge_tensors` with method `ties`), which the tool calls. "Majority sign" in A0.3 meant this. An exact tie gives the positive sign.
- **TIES trim** is the share of entries kept, per member and per tensor.
- **Ties.** Kept set by score: the lower expert index wins. Nearest kept expert: the lower index wins. Random groups differ in size by at most 1.
- **Precision.** Products, norms and cosines are computed in float32. Running totals across batches are float64, which is the type of HOPE's file.
- **I7** covers every kept expert except, in M-fold, the kept experts that received folded experts.
- **A group whose members were never selected** stops the build with an error. No fallback is defined. If it happens, the case is examined and decided by amendment.
- **B-cluster with N equal to 256** is the identity. It serves as the Identity baseline of the redirect format.

**A0.14 MLX details, 2026-11-19.**
What had been seen: the MLX side on the tiny random model. No output of the study's model.
- **Versions.** mlx 0.32.4, mlx-lm 0.32.2, transformers 5.2.0. mlx-lm asks for transformers 5.7.0 or later; the lock file overrides this to keep 5.2.0, the version the reference was written from and the version HOPE pins. The first load of the real weights checks that this holds. If it does not, the pin is changed by amendment and the reference is checked again against the new vendor code.
- **Conversion recipe, one for every arm and for Full:** bf16, then 4 bits, group size 64, affine, for every quantized layer including the router and the shared-expert gate. This is the recipe in the public config of `mlx-community/Qwen3.5-35B-A3B-4bit`. Full is our own conversion of the vendor weights with this recipe. The public 4-bit model is compared with it tensor by tensor as a check.
- **Kept experts.** The MLX quantizer treats each expert, each row and each group of 64 columns alone. A kept expert therefore gets the same packed weights, scales and biases in a built model as in the full model, and the copy step of A0.3 is not needed. I7 is checked on every build with the comparison function.
- **Calibration generation.** Greedy. The end-of-sequence token is not returned and not fed to the model.
- **Shared probe.** 2,048 token positions per draw, sampled with seed equal to the draw number from the prompt and generated tokens together. Every layer uses the same positions.
- **Statistics** use the expert outputs that the 4-bit model computes during the run.
- **Top-8 ties.** An exact tie at the eighth place could be resolved differently by two runtimes. The number of such ties on the calibration tokens is counted and reported.

**A0.15 Gate and selection, 2026-11-19.**
What had been seen: the analysis code on synthetic records, and a simulation of the whole procedure with placeholder parameters that are not estimates. No output of the study's model.
- **Finding.** The item-level test of A0.7 holds the five builds fixed. If two arms have the same quality on average but their builds differ by chance, the test can pass. In the simulation with placeholder values, the rate of false claims at 50% was 4.9% with builds of equal quality, 10.1% with a spread of 1 point between builds and 19.5% with 2 points. The scope sentence of A0.7 does not remove this risk for a reader.
- **Second condition of the gate.** At a rate, the gate passes when the permutation test passes and the soup arm is ahead of the pruning arm on all five builds, build D1 against build D1 and so on. Under equal average quality, five of five has a probability of 1 in 32, about 3%. The gate therefore holds its error rate under both readings of "no difference". This restores the consistency rule of section 7, now next to an item-level test and not in place of it.
- **Cost.** The power is lower. A2 reports the false positive rate and the power of the complete gate under both readings, with the noise of the pilot. If the power for 2 points is under 80%, the first paragraph of the report calls the study a pilot.
- **Arms eligible for selection:** S1-avg, S4-avg, S4-rand, S4-sal, S4-align, S4-TIES. S1-rep and S4-rep are controls and cannot be selected.
- **What the claim may say.** A pass supports "a model with soups keeps more than a pruned model of the same size". The sentence "the merged weights are the cause" needs one more result, reported next to the gate with no test: the selected soup arm against its control (S1-rep or S4-rep) on the test set, with its interval. If the interval includes zero, the report says that the gain cannot be attributed to the merged weights.
- **Selection measure:** the mean of the primary measure over the five builds. Ties: fewer soups first, then alphabetical order. Pruning ties: alphabetical order.
- **Decision states, in order:** "at least 2 points" (gate passes and one-sided lower bound above 2), "positive" (gate passes), "not supported by this design" (all other cases, including 25% not tested).
- **Intervals:** percentile method. **p value:** (1 + k) / (1 + 10,000), where k is the number of permutations with a statistic at or above the observed one. Pass at p of 0.05 or less.
- **A resample where Full scores zero** on a family is left out and counted.
- **Format failures (clarifies A0.6).** An empty or unparseable answer scores 0. A cut or repeated answer keeps the score its metric gives; the count of such answers scored as correct is reported per arm.

**A0.16 Attribution wording and first power figures, 2026-11-19.**
What had been seen: the simulation of the gate of A0.15 with placeholder parameters that are not estimates. No output of the study's model.
- **Attribution.** "The merged weights are the cause" is written only when the two-sided 95% interval of the selected soup arm against its control lies above zero. An interval that includes zero, or lies below zero, gives the sentence "the gain cannot be attributed to the merged weights".
- **Placeholder simulation, for the record.** False claims at 50% stayed between 1.9% and 3.3% for a spread between builds of 0, 1 and 2 points. Power for a true difference of 2 points was 10% to 25%, and for 5 points 57% to 92%. Five of five builds was the binding condition in every case. These values depend on placeholders. A2 replaces them with the noise of the pilot.
- **No change of design follows from placeholder values.** If A2 confirms low power for 2 points, the options are decided then, before any validation run: more builds per arm with a new consistency rule fixed by simulation, or the study is reported as a pilot that can see differences of about 5 points.

**A0.17 Feasibility look, 2026-11-19.**
What had been seen: nothing of the study's model. Julien asked what can run on the laptop to get a first sense before the full run.
- **Status.** Exploratory. It supports no claim of section 1. It uses no validation item and no test item. It may stop the study or remove arms, by a dated amendment. It cannot change the gate, the tests, the item sets or the meaningful difference.
- **Level 0, weights only.** The H3 diagnostic of A0.9, items (a), (b) and (c), on the full-precision weights of every layer.
- **Level 1, one small calibration pass.** The first 96 prompts of draw D1 (32 per source), prompt and greedy completion, on the public 4-bit model, since our own conversion is not yet checked. Computed per layer on the captured hidden states, at 25% and 50% removed with the REAP kept set: (i) the share of gate mass and of top-8 selections that goes to the removed experts; (ii) the relative error of the layer output against the full layer, for P-REAP, B-zero, B-const, B-rep4, B-soup1, B-soup4, S1-avg, S1-rep, S4-avg, S4-rep and S4-align; (iii) item (d) of A0.9; (iv) R1 (a) and the routing entropy of arXiv 2609.04453. The 96 prompts are a subset of D1 and stay calibration items.
- **Level 2, four builds on design items.** P-REAP, S1-avg, S4-avg and S4-rep at 50% removed, from the Level 1 statistics, scored on the design items of Math, Code, Short QA and Classification. No jury. This is also the timing run.
- **Reading rule, fixed now.** Level 1 measures a surrogate. A lower layer error for soups than for pruning is called "encouraging". A higher one is called "discouraging". Neither is called a result.
- **Record.** Every number goes to `feasibility/` with the script, the commit and the inputs, and is reported whatever it shows.

**A0.18 Assembly and plans, 2026-11-19.**
What had been seen: the assembler, the calibration runner and the check script on the tiny random model, and the real tokenizer files (no weights). No output of the study's model.
- **Builds are assembled in 4 bits.** A full-precision copy of a built model (72 GB) does not fit the disk. The assembler takes the packed kept experts and their router rows from the conversion of the full model, quantizes only the new experts and rows, and copies every other tensor. On the tiny model the result equals the conversion of a saved build, byte for byte, for every stock-format arm. On the real model the assembler compares every copied expert with a fresh quantization of the vendor tensor and stops on a difference.
- **A0.3 and A0.14 agree.** Copying a kept expert and quantizing it again give the same bytes. The assembler copies and verifies.
- **Plans.** A plan (kept set, groups, weights) is built from the statistics of one calibration draw and the full-precision vendor weights. The shared-probe similarity is computed with the full-precision expert weights in float32 on the probe hidden states of the 4-bit run.
- **Calibration prompt.** The raw prompt text in one user turn of the chat template, thinking off. Template tokens count in the statistics. Prompts run in the order of the item file.
- **Top-8 ties** are counted on the router probabilities in the model's own type, at the eighth place, per layer and token.
- **B-cluster is on hold.** Its merged experts need 32 GB in the redirect file format at 50% removed, next to a 20 GB model, on a 48 GB machine. It needs a format that stores those experts packed in 4 bits and loads one layer at a time. It is decided in A1: new format or arm dropped. It is not part of the feasibility look.
- **The version check of A0.14** on real weights is done by the conversion of the full model and by the parity check, both under the pinned versions.

**A0.19 Checks on the real weights, 2026-11-19.**
What had been seen: four checks of the setup on the real model (files in `checks/`). No generated answer, no score, no statistic of an arm.
- **Tokenizer and chat template:** pass. The fixed message renders as computed in advance, 20 token ids, thinking off.
- **Conversion of the full model:** pass. 40 layers of 256 experts, 19.5 GB, under the pinned versions (mlx 0.32.4, mlx-lm 0.32.2, transformers 5.2.0). This folder is the Full model of the study.
- **Comparison with the public 4-bit model:** same recipe and a 4-bit router and shared-expert gate in both. The public model also holds the vision tower. The shared tensors differ in 0.06 GB of 19.5 GB. The cause was not established; a different conversion tool or version is the likely one. The public model is therefore not used anywhere in the study.
- **Parity, invariant I6, layers 0, 13, 26 and 39:** pass. The MLX layer and the slow reference select the same experts. Largest differences: gates 9.2e-7, routed output 5.1e-5, shared-expert output 2.4e-6, inside the tolerance of 1e-5 of the largest magnitude. The check runs both sides on the unquantized vendor weights. It shows that the computation is the vendor's. It says nothing about the loss from 4-bit quantization, which affects every arm and the Full model alike.
- **Change to A0.17:** Level 1 of the feasibility look uses our own conversion of the full model, now checked, and not the public model.

**A0.20 Feasibility script, 2026-11-19.**
What had been seen: the script on the tiny random model and on random tensors of the real shape. No number of the real model.
- **Deviation at Level 0.** Item (c) of A0.9 uses alignment from activations. Level 0 has no activations. It matches hidden units from their input weights (correlation of the gate and up rows, Hungarian assignment), with expert 0 of each layer as the reference. The files name it "weight-matched alignment". Level 1 has the probe and uses the alignment of A0.3 for S4-align.
- **Level 0 uses all pairs of experts** (32,640 per layer), not a sample.
- **Labels for Level 1, fixed now.** For a soup arm at a rate: "encouraging" when its layer error is lower than the error of P-REAP in 30 or more of the 40 layers, "discouraging" when lower in 10 or fewer, "mixed" in between. The same three words apply to the arm against its control. The thresholds are a convention, with no statistical meaning.
- **Controls for these counts:** S1-rep for S1-avg; S4-rep for S4-avg and S4-align; B-const for B-soup1; B-rep4 and B-const for B-soup4.
- **Layer error:** the mean over probe tokens of the norm of the difference divided by the norm of the full routed output.
- **Token limit of the calibration pass:** 256, the provisional value of section 2.2.
- A group of removed experts that no calibration token selected stops Level 1 at that layer, as A0.13 says. The finished layers stay.

**A0.21 Result of Levels 0 and 1, and a revised Level 2, 2026-11-19.**
What had been seen: `feasibility/level0.md` and `feasibility/level1.md`, both exploratory. No generated answer has been scored.
- **Level 0.** Median over layers: difference of an expert from the layer mean 0.997 of the expert, sign agreement 0.501, cosine between experts 0.002, mean expert 0.076 of its members. Weight matching leaves these values almost unchanged.
- **Level 1, labels of A0.20.** Stock soups against P-REAP: lower layer error in 0 to 6 of 40 layers, "discouraging" at both rates. Redirect soups against P-REAP: 40 of 40, "encouraging" by the rule, but B-soup1 and B-soup4 have the layer error of B-zero to three decimals (0.129 at 25%, 0.285 at 50%), so the soup adds nothing to an empty answer. S1-avg has the layer error of S1-rep. Cosine of two experts' outputs on the same tokens: median 0.003.
- **Not planned and seen at Level 1.** B-zero has a lower layer error than P-REAP (0.129 against 0.207 at 25%, 0.285 against 0.427 at 50%). B-const is slightly lower again. B-rep4 is the highest. R1 (a): Spearman 0.981 pooled.
- **Reading.** A weight average of the removed experts computes close to nothing on this model. Hypothesis H1 has no support from the surrogate. The surrogate is one layer at a time with correct inputs and proves nothing about generated answers.
- **Decision of Julien:** check on generated answers before choosing between a short negative report and a study of what a pruned model should do with a token routed to a removed expert.
- **Level 2, revised (replaces the Level 2 of A0.17).** At 50% removed, kept set and constants from the Level 1 statistics (96 prompts of D1): P-REAP (assembled), B-zero and B-const (redirect on the Full model), S1-avg and S1-rep (assembled). Plus Full. Scored on the design items of Math (100), Code (50), Short QA (50) and Classification (50). No jury. Full is run twice and must give identical answers (I2).
- **Token limits of these runs:** the limits of the earlier reports for Math, Short QA and Classification, read from their code, and 512 for Code. They are provisional. A1 fixes the limits of the study.
- **Reading rule.** With 250 items, a difference under about 8 points of a family score is not interpreted. The look can say "collapses", "holds" or "ahead by a wide margin", per arm and family. It supports no claim.
- **Other models.** If B-zero is ahead of P-REAP on generated answers, the Level 1 measurement is ported to Gemma 4 26B A4B and Nemotron 3.5 Lightning 30B A3B, by a new amendment, each with its own reference and parity check.

**A0.22 Token limits of Level 2, 2026-11-19.**
What had been seen: the first run of the Full model on the design items at the limits of A0.21. No arm had been scored.
- **Finding.** Math: 88 answers not cut, 88 correct; 12 answers cut at 512 tokens, 1 correct. Code: 44 not cut, 38 correct; 6 cut, 0 correct. At 512 tokens the math score of the Full model measures the token limit.
- **Change.** Level 2 uses 2,048 new tokens for Math and Code. Short QA (32) and Classification (8) are unchanged: no answer was cut.
- **Runs.** The two runs of Full at 512 tokens are kept as the check of I2 only. Full is run again at the new limits, and every arm runs at the new limits. Kept scores use the Full run at the new limits.
- **Reported with every arm:** the number of answers cut at the limit and the number of repeated answers, since a damaged model may loop to the limit.
- **For A1.** The earlier reports used 512 for math on other models. The study's limits are fixed in A1 from the lengths observed here, and the comparison with the earlier reports is stated as a limit there.

**A0.23 Rule for token limits, 2026-11-19 (Julien: "pick the appropriate output size to avoid truncation").**
What had been seen: the finding of A0.22, and nothing more.
- **Rule.** A token limit must not decide a score. Before any scored run, the limit of each family is chosen from the answers of the Full model on the design items, so that no correct answer is cut.
- **How.** Run Full on the design items with a generous limit. Record the length of every answer. Set the limit of the family above the longest complete answer, with a margin, and state the margin. Run Full again at that limit: the number of cut answers must be zero, or each cut answer is examined and explained.
- **For the arms.** A damaged model can write longer or loop. The limit is the same for every arm and for Full. The number of cut answers and of repeated answers is reported for every arm and family, next to the score. A difference between two arms is not interpreted without these two counts.
- **A1 applies this rule** to fix the limits of the study, from the Full run of Level 2.
- **Earlier reports.** Their limits were chosen for other models. Before a comparison with them is written, the cut counts in their records are read.

**A0.24 Result of Level 2, a correction, and an extension, 2026-11-19.**
What had been seen: `feasibility/level2.md` (six arms, 250 design items, 50% removed) and `feasibility/level2/s1_new_row.txt`.
- **Level 2, 50% removed, correct items of 100 / 50 / 50 / 50 (Math, Code, Short QA, Classification).** Full 98 / 41 / 37 / 41. P-REAP 97 / 39 / 32 / 40. B-zero 97 / 40 / 34 / 42. B-const 94 / 39 / 34 / 43. S1-avg and S1-rep 98 / 39 / 32 / 41. Assembled models: 10.43 GB against 19.50 GB for Full. I2 holds at 512 tokens (250 of 250 identical). I7 holds on the three assembled models.
- **Reading.** No arm collapses. B-zero against P-REAP: 9 items differ of 250, 7 for B-zero; no family reaches 8 points. Not interpreted. At 50% removed these items do not separate the arms.
- **Correction.** In S1-avg and S1-rep the new router row is never in the top-8 of a probe token, in any of the 40 layers (mean rank about 120 of 128). The slot receives no token. S1-avg and S1-rep are therefore the same model, and their equal answers say nothing about merged weights. Two earlier readings were wrong for this reason: in A0.21, "S1-avg has the layer error of S1-rep" was taken as evidence about the weights; and the lead told Julien that Level 2 closed the question of the soup. It did not.
- **Cause.** The row rule of A0.3 takes the mean direction of the removed experts' router rows. Those rows are unrelated to each other, so their mean is preferred by no token.
- **What stands.** Levels 0 and 1. In the redirect format the soups do receive the gates of the removed experts, and B-soup1 and B-soup4 have the layer error of B-zero. This is a layer measure. No soup that receives tokens has been scored on generated answers.
- **Consequence for the stock format.** Every stock-format soup arm of A0.2 (S1 and S4, all recipes) depends on the row rule. No such arm is built again before a row rule is shown, by the selection share on probe tokens, to route to the soup a share of tokens comparable to the share its members had.
- **Extension of the look (exploratory, same rules as A0.17 and A0.21, limits of A0.22):**
  1. The selection share of the four new rows of S4-avg at 50% removed, computed from the calibration statistics and the router weights. No model run.
  2. B-soup1 and B-soup4 at 50% removed, on the same 250 design items.
  3. 75% removed (64 experts kept): P-REAP, B-zero and B-soup4, on the same items. The tools accept the rate 75 for the design role only, by a tested change. The plan of the study keeps 25% and 50%.
- **Memory.** The generator sets no limit on the MLX cache, and the peak footprint of a run is 35 to 36 GiB for a 19.5 GB model. This is corrected before any long run.

**A0.25 Result of the extension of Level 2, 2026-11-19.**
What had been seen: `feasibility/level2.md` with the extension (eight arms at 50% removed, three arms at 75% removed, the selection shares, the memory check). Exploratory, one build per arm, 250 design items. It supports no claim.
- **Stock format, four soups.** The four new rows of S4-avg at 50% removed are selected by 0.2% to 1.8% of the probe tokens. Their members were selected by 9% to 70% of the tokens in the full model. The row rule of A0.3 fails for four soups as it does for one. The consequence written in A0.24 stays.
- **Redirect format, 50% removed, correct items of 100 / 50 / 50 / 50.** B-soup1 96 / 39 / 35 / 43. B-soup4 95 / 40 / 32 / 41. The soup does receive traffic here: 88% of the probe tokens select at least one removed expert, with 0.29 of the gate mass. B-soup1 against B-zero: 6 items differ of 250, 3 each way. B-soup4 against B-zero: 7 items differ, 1 for the soup. No family reaches 8 points. Not interpreted.
- **75% removed, 64 experts kept.** P-REAP 94 / 30 / 28 / 40. B-zero 91 / 30 / 26 / 31. B-soup4 92 / 27 / 26 / 31. Full 98 / 41 / 37 / 41. B-zero against P-REAP: 30 items differ of 250, 22 for P-REAP. Classification carries most of it: 18 points, 10 items against 1. B-soup4 against B-zero: 12 items differ, 5 for the soup.
- **Reading.** (1) In this look, a soup of the removed experts adds nothing to "answer nothing", at 50% and at 75%, in a format where it receives the tokens. (2) The lead of Level 1, that "answer nothing" has a lower layer error than standard pruning (0.285 against 0.427 at 50%), does not carry to generated answers: no visible difference at 50%, and standard pruning ahead at 75%. The layer error was measured on the hidden states of the full model, one layer at a time. It does not include the effect of one changed layer on the next. It is not used again as a predictor of answer quality. (3) The classification difference at 75% is the only one above the 8-point resolution of A0.21. It is one build and one of many uncorrected comparisons.
- **Limits.** At 75% removed, 9 to 13 of 50 code answers are cut at 2,048 tokens and 5 to 8 are unparseable, in every arm. The code scores at 75% mix quality and loops.
- **Sizes.** Assembled P-REAP at 75% removed: 5.49 GiB, against 9.72 GiB at 50% and 18.16 GiB for Full (same unit).
- **Memory.** The generator sets an MLX cache limit of 2 GiB and clears the cache after each item. Outputs are identical on 20 items before and after the change. Peak footprint of a full run: 7.2 to 22.5 GiB, from 35.3 to 36.4 GiB.
- **Tools.** Rate 75 is accepted for the design role only (`expert_soup/make_plan.py`, `soup_eval/schema.py`), by tested changes. The plan of the study keeps 25% and 50%.
- **Open decision, for Julien.** The look gives no support to the soup in either format. The port of Level 1 to a second and a third model had one condition, "answer nothing" ahead on generated answers. The condition is not met.

**A0.26 Closing round of the feasibility look, with a stop rule, 2026-11-19.**
What had been seen: everything in A0.25, and the table of expert-output cosines of `feasibility/level1.md` (over all pairs of a layer, mean over layers: median 0.003, 95th percentile 0.015). Julien's decision: one closing round, then stop. Written before any run of this round. Exploratory, same rules as A0.17, A0.21 and A0.24, limits of A0.22, the 250 design items, calibration D1 (96 prompts), one build per arm.
- **Step 1, do similar experts exist? No generated answer.** Per layer, the cosine of A0.3 between the outputs of every pair of the 256 experts on the probe (32,640 pairs per layer). Reported per layer and pooled: the maximum, the 99th and 99.9th percentile, the number of pairs at or above 0.1, 0.2 and 0.5, and the ten highest pairs with their frequency rank and whether REAP keeps or removes each member at 50%. Convention fixed now: a "similar pair" is a pair at or above 0.5. The same counts on the tokens where both experts of the pair are selected are reported next to it, when a pair has at least 20 such tokens.
- **Step 2, two scored recipes in the redirect format.** New arms for the design role only: B-soup4-TIES and B-soup4-align. Each has the kept set and the four groups of B-soup4 at the same rate. Only the recipe differs: TIES with the settings of A0.3 and A0.13 (base = group mean, trim 0.2, sign by mass, scale 1), and the alignment of A0.3 (hidden units matched to the group's best member on the probe, then averaged). Both at 50% and at 75% removed. Four runs. They run whatever step 1 finds. Before scoring, each spec is checked against the slow reference on one layer.
- **Reference arms:** B-zero and B-soup4 at the same rate, from A0.25. Not rerun.
- **Stop rule.** If neither new arm is ahead of B-zero at the same rate by 8 points or more in at least one family, the look ends. No further recipe, row rule or format is tried, and the full study of this protocol is not run. If one arm is ahead by 8 points or more in a family, that arm and B-zero are rebuilt from a second calibration draw and scored again before anything is read from it.
- **Not tested, by decision:** a new router row rule for the stock format (the redirect format already gives the soup the gates of its members), and any recipe that trains (outside the zero-spend scope, and a different comparison).
- **Arm list of the study:** unchanged. The two new arms do not enter A0.2.

**A0.27 Result of the closing round, and the end of the look, 2026-11-20.**
What had been seen: `feasibility/level2.md`, section "Closing round (A0.26)", and `feasibility/level2/pairs.txt`. Exploratory, one build per arm, 250 design items. It supports no claim.
- **Step 1, similar experts.** Of 1,305,600 pairs in 40 layers, 1 pair is at or above 0.5 (0.52, layer 39, both members kept by REAP). 599 pairs are at or above 0.2 and 5,547 at or above 0.1. The 99th percentile is 0.054. On the tokens where both experts are selected (14,919 pairs with at least 20 such tokens): 2 pairs at or above 0.5, 245 at or above 0.2. By the convention of A0.26, this model has almost no similar experts.
- **Step 2, correct items of 100 / 50 / 50 / 50.** At 50% removed: B-soup4-align 95 / 40 / 33 / 41; B-soup4-TIES 0 / 0 / 0 / 0. At 75% removed: B-soup4-align 93 / 27 / 26 / 33; B-soup4-TIES 2 / 0 / 0 / 0. References: B-zero 97 / 40 / 34 / 42 at 50% and 91 / 30 / 26 / 31 at 75%.
- **Aligned soup against B-zero, 250 items pooled:** 6 items differ at 50% (1 for the soup), 11 at 75% (6 for the soup).
- **TIES soup.** The answers are garbled text in every family. The stored experts equal the recipe of A0.3 and A0.13, and the forward pass agrees with the slow reference on one layer. The cause was not measured. A likely one, not tested: with unrelated members, the mean of the trimmed entries that agree in sign is much larger than the plain mean, and the soup receives the summed gates of all its members. The result says that this recipe with these settings damages the model. It is not a result on TIES in general.
- **Stop rule of A0.26: met.** No new arm is ahead of B-zero by 8 points in any family at either rate. The look ends. No further recipe, row rule or format is tried. The full study of this protocol is not run: no validation item and no test item was scored, and the item files stay unread for any later study.
- **A correction to stored records.** The code scores of B-soup4-align at 75% were stored as 0 of 50 after a Docker restart. A rescore in the sandbox gave 27 of 50. The records were corrected with `soup_eval score --rescore-code --fix`, the original file is kept, and a second rescore of the 750 code records of the round gave 0 mismatches. The harness stored a failed sandbox as a wrong answer without an error: this defect is open.
- **Known defects, not corrected:** float32 underflow in the alignment for a few hidden units; an unstable tie rule in the TIES trim (at most 0.03% of entries on the checked layer); the build-twice check was not run for the two new arms.

**A0.28 Two more models, measurements only, 2026-11-20.**
What had been seen: everything in A0.27. Julien's decision: test on Gemma 4 and Nemotron whether the experts of a layer are unrelated there too, before the paper extends its claim. Written before any run on these models. Exploratory, zero spend, no validation item and no test item. This is not the full study, which stays stopped by A0.27.
- **Models.** The local MLX 4-bit builds `mlx-community/gemma-4-26b-a4b-it-4bit` and `mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit`, read from the local cache, nothing downloaded. The snapshot revision of each is recorded.
- **Facts sheet first, per model.** Number of MoE layers, experts per layer, experts selected per token, shared or always-on experts, the tensors of one expert, and the gate rule, each with the file and line of the model code that states it. No number of this amendment is computed before the sheet is written.
- **Slow reference and parity, per model.** A slow reference of the routed layer output written from that code. Check I6 (selected experts, gates and layer output against the model's own module on probe tokens) passes before any number counts.
- **Precision, a stated deviation.** The weights are the dequantized 4-bit weights; the full-precision files of these two models are not on disk. Control: the weight measures of Level 0 and the pair counts of A0.26 step 1 are repeated on the 4-bit weights of Qwen (`models/full-4bit`) and printed next to the full-precision values already on file. The two new models are read against the Qwen 4-bit values.
- **Calibration.** The same 96 prompts of draw D1, the model's own chat template, greedy completion, and a probe of 2,048 tokens by the rule of Level 1.
- **Tier 1, weights only:** the Level 0 measures (difference of an expert from the layer's mean expert against the expert, sign agreement between two differences, cosine between experts, size of the mean expert against its members).
- **Tier 2, one calibration pass:** (a) the pair counts of A0.26 step 1 on expert outputs, on all probe tokens and on co-selected tokens; (b) with the REAP kept set at 25%, 50% and 75% of the experts removed in every layer, the share of gate mass and of selections that goes to the removed experts; (c) the selection share of the new router row of S1-avg and of the four rows of S4-avg at 50%, by the row rule of A0.3, next to the share of their members. For a gate with a bias per expert, the new bias is the mean of the members' biases with the same weights as the row. If the gate of a model does not select by ranking a score per expert, (c) is not computed for it and the sheet says why.
- **Reading convention, fixed now.** A model "agrees with Qwen" when under 0.01% of its pairs are at or above 0.5 and under 0.5% are at or above 0.2, on all probe tokens. Qwen has 1 pair and 599 pairs of 1,305,600. The thresholds are a convention with no statistical meaning.
- **Tier 3, generated answers, is not part of this amendment.** It needs a new amendment after Tiers 1 and 2 are read, and it runs only on a model that agrees with Qwen. A model that does not agree is examined first, and Julien decides.

**A0.29 A soup group whose members were never selected, 2026-11-20.**
What had been seen: Gemma 4 facts sheet, parity (passed on layers 0, 15, 29), Tier 1, and the Tier 2 log, which stopped in layer 2 at 50% removed: in one of the four groups of S4-avg, no member was selected by any calibration token, so the weighted row rule of A0.3 and A0.13 gives no direction. No Tier 2 number had been read.
- **Rule, for A0.28 Tier 2 (c) on every model.** A group whose members have zero selections on the calibration run gets no new row. It is reported as "no row: members never selected", with its member count, and counts as a selection share of 0 for the new row. The members' own share in the full model is still reported (zero on the calibration tokens, and its value on the probe tokens).
- **Also reported, per model and rate:** the number of layers with such a group and the number of experts in them, and the number of experts never selected on the calibration run, per layer.
- No other measure changes. The rule applies to Qwen too; Qwen's committed results had no such group.

**A0.30 Nemotron parity at exact ties, and a check of the Gemma result, 2026-11-20.**
What had been seen: `feasibility/models/summary-without-nemotron/summary.md` (Gemma 4 does not agree with Qwen: 27.2% of pairs at or above 0.2, against 0.05%; the new row of S1-avg receives 95.9% of probe tokens, against 0.00% on Qwen), `gemma4/tier1.md`, `gemma4/tier2.md`, `nemotron/facts.md`, and `nemotron/parity.strict.fail.json` with `parity_ties.json`.
- **I6 at exact ties.** I6 passes when, on every probe token, the selected sets are equal, or differ only by experts whose ranking values are exactly equal at place k (the last place selected); the gates of the common experts and the layer output are within the tolerance of A0.19. The number of tokens with such a tie is reported per layer. Reason: on Nemotron the ranking value is a saturated sigmoid plus a bias near 35, and two experts can tie exactly; the two runtimes resolve the tie differently (A0.14). The strict file is kept as `parity.strict.fail.json`.
- **Completion length.** The calibration of A0.28 uses the completion limit of Level 1 (256 tokens, A0.20). Confirmed.
- **Check of the Gemma result: a shared component.** Gemma's experts are unrelated in their weights (cosine 0.002) and related in their outputs. A distribution that has moved as a whole can come from one direction that every expert's output shares on a token. Measure, on every model (Qwen full, Gemma 4, Nemotron), on the probe tokens, on the expert inputs of A0.28: (1) for each token and layer, the mean output over all experts of the layer; the pair counts of A0.26 step 1 recomputed on the outputs minus that mean ("centered pairs"); (2) per expert, the mean over tokens of the cosine between its output and that mean output; (3) the share of the summed squared norm of the outputs that the mean output carries, per layer. Reported next to the raw pair counts. The reading convention of A0.28 is also applied to the centered pairs, in its own line. No reading is fixed for (2) and (3).
- **Not changed:** the reading convention of A0.28 on the raw pairs, and its line for Gemma ("does not agree"). Julien decides what follows after these numbers are read. Tier 3 still needs its own amendment.

**A0.31 Correction of the tie rule of A0.30, 2026-11-20.**
What had been seen: `nemotron/parity.a030.fail.json` and `nemotron/parity_tie_gates.json` (selections differ only at exact ties: 1 token in layer 27, 1 in layer 51; layer output and gates pass on every other token), and `summary-pending-nemotron/summary.md` (the shared-component check on Qwen and Gemma). No Nemotron Tier 1 or Tier 2 number exists.
- **The error in A0.30.** It asked for the gates of the common experts to agree at a token where the runtimes chose different tied experts. Nemotron normalizes the gates over the selected experts, so a different sixth expert changes every gate of that token. The rule could not hold, by construction.
- **Rule.** Gates and layer output are compared on the tokens where the selected sets are equal, as in the parity checks of Qwen and Gemma. At a token where the sets differ, only the exact tie at place k is checked. Per layer, two counts are reported: tokens with an exact tie at place k, and tokens where the sets differ at such a tie.
- **Norm share of the mean output (A0.30, item 3).** Defined as E times the sum of |m|² over tokens, divided by the sum of the squared output norms of all experts over tokens: the squared norm of the mean against the mean squared norm of one expert's output. It lies between 0 and 1.
- **Known limit.** The float32 accumulation of the output similarity differs from a float64 one by up to 1.2e-5 on a cosine near 0.55 (two values in Gemma layer 4). No count at the thresholds changes.

**A0.32 Tier 3 on Gemma 4: generated answers, with a stop rule, 2026-11-20.**
What had been seen: `feasibility/models/summary.md` (four rows; Nemotron agrees with Qwen; Gemma does not, raw and centered; the new row of S1-avg on Gemma receives 95.9% of probe tokens against 97.99% for its members), and every Qwen result of A0.21 to A0.27. Julien's decision: test on generated answers the one model where a merge receives traffic. Written before any generated answer of Gemma. Exploratory, zero spend, the 250 design items, the token limits of `feasibility/level2/limits.2048.json`, calibration D1 of A0.28 (96 prompts), the REAP kept set of that calibration, one build per arm. A0.28 said a model that does not agree is examined first: A0.30 and A0.31 are that examination.
- **Arms.** At 50% removed (64 experts kept of 128): P-REAP, B-zero, B-soup1, B-soup4-align, S1-avg, S1-rep. At 75% removed (32 kept): P-REAP, B-zero, B-soup1, B-soup4-align. Plus Full once. Eleven runs. Definitions as for Qwen (A0.2, A0.3, A0.13, A0.26), with the kept set, groups and recipes computed on Gemma.
- **S1-avg and S1-rep are allowed on Gemma.** A0.24 forbids a stock-format soup until its row is shown to receive a share of tokens comparable to its members. On Gemma it does (95.9% against 97.99%). The new row follows A0.3. Gemma multiplies each selected expert's gate by `per_expert_scale`; the new expert's scale is the mean of its members' scales with the same weights as the row (S1-avg), or the scale of the representative member (S1-rep).
- **Implementation without an assembler.** The removed experts are excluded by setting their router score to minus infinity before the top-8, so selection, softmax and gates are those of a model without them. The soup is one or four extra experts with their own rows. The output equals that of an assembled model of the same experts; parity I6 (rule of A0.31) checks it on layers 0, 15 and 29 for every arm against a slow reference before scoring. Sizes are computed, not measured.
- **Harness.** Gemma's chat template with `enable_thinking=False`, as in A0.28. Scoring as for Qwen. The Docker sandbox must run; the harness refuses otherwise. After the last run, every code record of the eleven runs is rescored in the sandbox, and the mismatches are reported.
- **Stop rule.** A reuse arm is B-soup1, B-soup4-align or S1-avg. If no reuse arm is ahead of B-zero by 8 points or more in at least one family, at either rate, the look on Gemma ends, and the paper states that the reuse arms add nothing to "answer nothing" on Gemma either. For S1-avg the comparisons with P-REAP and S1-rep are printed as well. If one reuse arm is ahead, that arm, B-zero (and S1-rep for S1-avg) are rebuilt from a second calibration draw of 96 prompts of D1's sources, taken by the rule of A0.20 with the next unused prompts, and scored again; the lead is read only if it holds on both draws. Nothing else is tried.
- **Also, before the paper:** every code record of the Qwen design runs of A0.21 to A0.27 is rescored in the sandbox, because a failed sandbox was once stored as a wrong answer (A0.27). Mismatches are reported, not corrected, and the author decides.

**A0.33 A zero expert behind the new row, Gemma 4, 2026-11-20.**
What had been seen: the stored scores of Full, P-REAP, B-zero, B-soup1, B-soup4-align and S1-avg at 50% removed on Gemma (S1-avg 89 / 25 / 9 / 39; B-zero 88 / 23 / 4 / 31; P-REAP 87 / 4 / 15 / 39), and the first 51 math answers of S1-rep (1 correct, all cut at 2,048 tokens, repeated text). Julien's decision: one more arm.
- **Why.** On Gemma the new row of S1 is selected by about 96% of probe tokens. S1-rep puts one real expert there and collapses. The mean of the removed experts is about 0.1 of a member's norm (Tier 1). S1-avg may then win over B-zero only because its slot is nearly empty, not because the merged weights carry anything.
- **Arm S1-zero, 50% removed, design role only.** The kept set, the new row and the gate rule of S1-avg; the new expert has all weights zero. Same items, limits, calibration and parity rule as A0.32.
- **Reading, fixed now.** If S1-zero is within 8 points of S1-avg in every family, the lead of S1-avg is credited to the new slot and not to the merged weights; S1-avg is then not rebuilt under the stop rule of A0.32, and the paper says so. If S1-avg is ahead of S1-zero by 8 points or more in a family, S1-avg and S1-zero join the rebuild of A0.32.
- The stop rule of A0.32 is otherwise unchanged. Nothing else is added.

**A0.34 Result of Tier 3 on Gemma 4, and the end of the experiments, 2026-11-21.**
What had been seen: `feasibility/models/gemma4/tier3.md` (first draw, 13 runs), the second-draw records of B-zero and B-soup4-align at 50% and 75% removed, the two rescores of every Gemma code record and the rescore of every Qwen code record. Exploratory, design items, one build per arm and draw. It supports no claim of section 1.
- **A second stored-score defect, corrected.** The code records of P-REAP at 50% removed stored 4 of 50 correct; two independent rescores in the sandbox give 25 of 50, with the same 21 items. The records were corrected with `soup_eval score --rescore-code --fix`; the original file is kept as `feasibility/models/gemma4/tier3/logs/P-REAP.r50.D1.records.code.before_fix.jsonl`. Every other Gemma run and every Qwen run of A0.21 to A0.27 rescore with 0 mismatches. The cause in the harness is not found; it is open.
- **Merged soup with its own row (A0.33).** S1-avg is within 8 points of S1-zero in every family (−1, +6, −2, 0). Its lead over B-zero is credited to the new slot, not to the merged weights. S1-rep, one real expert behind the same row, collapses (1 / 0 / 0 / 0).
- **Aligned soups, two draws, correct items of 100 / 50 / 50 / 50.** At 50% removed: B-soup4-align 92 / 26 / 20 / 40 and 95 / 22 / 5 / 40; B-zero 88 / 23 / 4 / 31 and 92 / 24 / 1 / 38. At 75% removed: B-soup4-align 11 / 0 / 0 / 16 and 10 / 0 / 0 / 2; B-zero 1 / 0 / 0 / 2 and 0 / 0 / 0 / 2.
- **Leads that hold on both draws, by the letter of A0.32:** short QA at 50% removed (+32 and +8 points) and math at 75% removed (+10 and +10). Classification does not hold (+18 then +4 at 50%; +28 then 0 at 75%).
- **Reading.** Neither held lead is a usable gain. Short QA on Gemma mostly measures answer length (the full model has 16 of 50 by exact match), and the second-draw lead is at the limit (5 items against 1). The math lead at 75% is 10 against 0 of 100 in a model that has collapsed. Against standard pruning, the deployable reference, B-soup4-align at 50% removed (first draw) is ahead by 5, 1, 5 and 1 items; standard pruning was not rebuilt on the second draw, and B-zero alone moved by up to 7 items between draws. B-soup4-align costs 2.6% more of Full's size than standard pruning at 50% removed (computed).
- **Draw noise.** One build per arm and draw moves a family score by up to 14 points between two calibration draws of 96 prompts (B-zero, classification, 50% removed). The 8-point resolution of A0.21 is under that noise.
- **End.** All planned experiments are done. Nothing else is run under this protocol. The validation and test items were never scored.

**A0.35 Correction of A0.34, 2026-11-21.** Found by `paper/check_numbers.py`. (1) A0.34, "Draw noise", says one build moves a family score by up to 14 points between the two calibration draws. The 14 holds for B-zero (classification, 50% removed, 31 to 38 of 50). Across arms the largest change is 30 points (B-soup4-align, short QA, 50% removed, 20 to 5 of 50), and 28 points for B-soup4-align, classification, 75% removed (16 to 2). The reading of A0.34 stands and is stronger. (2) The stock-format soup S1-avg on Qwen merges 129 removed experts (N-1 kept experts and the soup at 50% removed); 128 is the member count of the redirect soup B-soup1. (3) The files `feasibility/models/gemma4/tier3.rescore.{json,md}` and `tier3.rescore.second.md` show the state before the correction of the P-REAP records (stored 4, recomputed 25, 21 mismatches); the corrected records agree with 25.

**A0.36 Tier 3 on Nemotron 3.5 Lightning 30B A3B: generated answers in the redirect format, with a stop rule, 2026-11-29.**
What had been seen: every Qwen result of A0.21 to A0.27; every Gemma result of A0.32 to A0.34 (Tier 3, two draws, the rescores); for Nemotron, Tiers 1 and 2 (A0.28), the parity of the router at exact ties (A0.30, A0.31) and the shared-component check (`feasibility/models/nemotron/`). No generated answer of Nemotron and no Nemotron arm exists. Julien's decision (2026-11-29): run Tier 3 on Nemotron, so that the claim of the paper on soups scored on generated answers covers all three models. A0.28 allows Tier 3 on a model that agrees with Qwen, and Nemotron agrees (under 0.01% of pairs at or above 0.5 and under 0.5% at or above 0.2). Exploratory, zero spend, the 250 design items, the token limits of `feasibility/level2/limits.2048.json`, calibration D1 of A0.28 (96 prompts) and its REAP kept set, one build per arm. The validation and test items are not scored.
- **Prediction, written before any run.** As on Qwen, no reuse arm leads B-zero by 8 points or more in any family, at either rate. A lead that appears is read only under the stop rule below.
- **Format.** The redirect format only (family B of A0.2). The stock-format soups S1-avg and S1-rep are not run: A0.24 forbids a stock-format soup until its router row receives a share of tokens comparable to its members, and on Nemotron the averaged row receives 0.03% of probe tokens against 97% for its members (A0.28 Tier 2 (c)).
- **Arms.** At 50% removed (64 experts kept of 128): P-REAP (stock format, the kept experts only), B-zero, B-soup1, B-soup4-align. At 75% removed (32 kept): the same four. Plus Full once. Nine runs. Definitions as for Qwen and Gemma (A0.2, A0.3, A0.13, A0.26), with the kept set, the groups and the recipes computed on Nemotron: one group (B-soup1), or four groups by average linkage on the probe similarity (B-soup4-align, the cosine of the expert outputs on the 2,048 probe tokens, A0.3), alignment of the hidden units to the group's best member on the probe. Nemotron's experts have two matrices (`fc1`, `fc2`, no gate projection, `relu2`), so the hidden units of an expert are the 1,856 rows of `fc1` with the columns of `fc2` that read them.
- **Gate rule of Nemotron, read in the vendor code (`mlx_lm/models/nemotron_h.py`, facts sheet of A0.28).** `scores = sigmoid(x W^T)` in float32; the ranking value is `scores + e_score_correction_bias`; the top 6 of the ranking value; the gates are the plain `scores` of the selected experts, divided by their sum plus 1e-20 and multiplied by 2.5. The shared expert runs for every token in every arm and is never changed.
- **Redirect format on Nemotron, fixed now.** The original router and top 6 run over all 128 rows, with the original gates. The gates are not renormalized after a removal (A0.13): in B-zero the gates that pointed to removed experts are lost, and the remaining gates sum to less than the original sum. A selected removed expert is answered by nothing (B-zero) or by the soup of its group; the gates of the slots that point to the same soup are added, and the soup runs once per token with the sum. This is the rule of Qwen and Gemma. The other reading, renormalizing over the kept experts that were selected, is not run: it is the stock format of P-REAP.
- **Stock format of P-REAP on Nemotron.** A removed expert is excluded by setting its ranking value to minus infinity before the top 6, so selection and gates (the normalization over the six selected experts, times 2.5) are those of a model without it. The router rows and the bias entries of the kept experts are unchanged.
- **Implementation without an assembler,** as A0.32: the model on disk is the Full model; an arm is a description of each MoE layer (23 of 52 layers) that modules put on the loaded model. The soups are new experts in the format of the model's own experts, stored in bf16 and quantized with the group size, bits and mode of the experts they sit beside. Sizes are computed, not measured.
- **Parity I6 before any run.** For every arm, on the first, the middle and the last MoE layer (layers 1, 27 and 51), the layer of the study's run is compared with a slow reference written from the vendor code, by the rule of A0.31 (selected sets equal, or different only at an exact tie at place k; gates and layer output within 1e-5 of the largest magnitude on the tokens where the sets are equal; the shared expert on every token). The harness refuses an arm whose parity file has not passed.
- **Harness.** The chat template of the Nemotron snapshot with `enable_thinking=False` (facts sheet of A0.28); generation stops before the ids 2 and 11. Scoring as for Qwen and Gemma. The Docker sandbox must run; the harness refuses otherwise. After the last run, every code record of the nine runs is rescored in the sandbox twice, by independent scripts, and the mismatches are reported, because a failed sandbox was stored as a wrong answer twice (A0.27, A0.34). The cause in the harness is still open.
- **Stop rule.** A reuse arm is B-soup1 or B-soup4-align. If no reuse arm is ahead of B-zero by 8 points or more in at least one family, at either rate, the look on Nemotron ends, and the paper states that the reuse arms add nothing to "answer nothing" on Nemotron either. The comparisons with P-REAP are printed as well. If one reuse arm is ahead, that arm and B-zero are rebuilt from a second calibration draw of 96 prompts of D1's sources, by the rule of A0.20 with the next unused prompts, and scored again; the lead is read only if it holds on both draws. Nothing else is tried.
- **Reading.** Scores are correct items of 100 / 50 / 50 / 50 (math, code, short QA, classification). A difference under 8 points is not interpreted (A0.21). An arm "collapses" on a task as in the paper (at least 8 points under Full and under half of its score). One build per arm; the 30-point shifts between draws seen on Gemma (A0.35) apply here too.
- **If the harness or an arm cannot be built to this rule,** the case stops and Julien decides by a new amendment. Nothing is improvised.

**A0.37 Result of Tier 3 on Nemotron, and the end of the experiments, 2026-11-29.**
What had been seen: `feasibility/models/nemotron/tier3.md` (nine runs, D1), the two rescores of every code record (`tier3.rescore.md`: 9 runs, 0 mismatches; `soup_eval score --rescore-code`: 2,250 records, 0 mismatches). Exploratory, design items, one build per arm. It supports no claim of section 1.
- **Scores, correct share of 100 / 50 / 50 / 50 items (math, code, short QA, classification).** Full 99 / 80 / 86 / 76. At 50% removed: P-REAP 91 / 54 / 78 / 78; B-zero 87 / 58 / 72 / 80; B-soup1 86 / 60 / 72 / 80; B-soup4-align 92 / 56 / 74 / 78. At 75% removed: P-REAP 64 / 18 / 56 / 54; B-zero 59 / 22 / 48 / 48; B-soup1 58 / 20 / 48 / 48; B-soup4-align 66 / 22 / 54 / 52.
- **Stop rule of A0.36.** No reuse arm is ahead of B-zero by 8 points or more in any family, at either rate (largest: B-soup4-align, math, 75% removed, +7). The look on Nemotron ends; no second draw is built. The prediction of A0.36 holds.
- **Reading.** As on Qwen, the soups add nothing to "answer nothing" on Nemotron. B-soup1 gives B-zero's scores within 2 points in every family. No arm is 8 points from P-REAP at 50% removed. At 75% removed code collapses in every arm.
- **End.** All planned experiments are done. Nothing else is run under this protocol.

**A0.38 Standard pruning on the second calibration draw of Gemma 4, 2026-11-29.**
What had been seen: every result of A0.21 to A0.37, including the Gemma second-draw scores of B-zero and B-soup4-align (A0.34) and two outside reviews of the report draft (GPT-6.1 Sol, Gemini 3.6 Flash, 2026-11-29), which both name the missing second-draw build of P-REAP as the main confound of the Gemma comparison against standard pruning. Julien's decision (2026-11-29): build and score P-REAP on draw 2. Exploratory, zero spend, design items, the limits and harness of A0.32.
- **Arms.** P-REAP at 50% and 75% removed, built from calibration draw 2 of A0.32 (`feasibility/models/gemma4/draw2/calibration/`, the REAP kept set of that draw), into `tier3.D2/` and `runs/gemma4/design/P-REAP/r<rate>/D2`, by `run_tier3_draw2.sh` (build, parity I6 on layers 0, 15 and 29 by the rule of A0.31, run). Nothing else is built.
- **Rescore.** Every code record of the two runs is rescored in the sandbox twice, as in A0.36.
- **Reading, fixed now.** B-soup4-align is compared with P-REAP at the same rate on each draw. A lead of B-soup4-align over P-REAP counts only if it is 8 points or more in the same family on both draws. The draw-to-draw shift of P-REAP is reported next to those of B-zero and B-soup4-align. No other comparison is added, and no arm is rebuilt again.
- **End.** After these two runs nothing else is run under this protocol.

**A0.39 Result of A0.38, and the end of the experiments, 2026-11-29.**
What had been seen: the records of P-REAP at 50% and 75% removed on draw 2 (`runs/gemma4/design/P-REAP/r<rate>/D2`), parity passed for both specs, the rescore of every Gemma code record (`tier3.rescore.json`, 0 mismatches) and a second rescore (`soup_eval score --rescore-code`, 4,500 records, 0 mismatches).
- **Scores on draw 2, correct items of 100 / 50 / 50 / 50.** P-REAP at 50% removed 93 / 25 / 17 / 38; at 75% removed 29 / 0 / 1 / 22. On draw 1 they were 87 / 25 / 15 / 39 and 15 / 0 / 2 / 10.
- **Reading of A0.38.** B-soup4-align against P-REAP, in points, draw 1 then draw 2. At 50% removed: math +5, +2; code +2, -6; short QA +10, -24; classification +2, +4. At 75% removed: math -4, -19; code 0, 0; short QA -4, -2; classification +12, -40. No lead of 8 points or more holds on both draws. Standard pruning moves by up to 24 points between draws (classification, 75% removed).
- **End.** All planned experiments are done. Nothing else is run under this protocol.

**A0.10 Amendments to come.**
- A1, before the noise pilot, after the timing run on design items: calibration size, token limits, judges and jury cost, near-duplicate threshold, pinned versions, the final list of arms.
- A2, after the noise pilot, before validation: the noise estimate, the simulated error rate and power.
- Runs on design items (timing run, noise pilot, operator settings, invariants) are allowed before A1 and A2. No validation or test item is scored before A2 is committed. The runner refuses otherwise.
