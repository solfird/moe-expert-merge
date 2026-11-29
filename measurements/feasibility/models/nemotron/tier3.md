# Tier 3 of A0.36: generated answers on Nemotron 3.5 Lightning 30B A3B, with a stop rule

Exploratory, zero spend: the 250 design items (math 100, code 50, short_qa 50, classification 50), the token limits of the limits file (summary 120, math 2048, code 2048, short_qa 32, classification 8), calibration draw D1 of 96 prompts, one build per arm, no jury. Model `mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit`. The arms are put on the loaded model without an assembler (in the stock format of P-REAP the removed experts are excluded by setting their ranking value to minus infinity before the top 6; in the redirect format the original router and top 6 run over all 128 rows and a selected removed expert is answered by nothing or by its soup); every arm passed the parity check I6 (rule of A0.31) on layers 1, 27 and 51 before it was scored.

## Scores at 50% removed

Family score (share of correct items, 0 to 100) and, in brackets, the kept score against Full (100 x arm / Full).

| arm | math | code | short_qa | classification |
|---|---|---|---|---|
| Full | 99.0 (100.0) | 80.0 (100.0) | 86.0 (100.0) | 76.0 (100.0) |
| P-REAP | 91.0 (91.9) | 54.0 (67.5) | 78.0 (90.7) | 78.0 (102.6) |
| B-zero | 87.0 (87.9) | 58.0 (72.5) | 72.0 (83.7) | 80.0 (105.3) |
| B-soup1 | 86.0 (86.9) | 60.0 (75.0) | 72.0 (83.7) | 80.0 (105.3) |
| B-soup4-align | 92.0 (92.9) | 56.0 (70.0) | 74.0 (86.0) | 78.0 (102.6) |

### Items, format failures, cut or repeated answers, 50% removed

| arm | family | items | correct | empty | cut | repeat | unparseable | cut or repeated | of which scored correct | tokens p50 | tokens p90 | tokens max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Full | math | 100 | 99 | 0 | 0 | 0 | 0 | 0 | 0 | 201 | 314 | 481 |
| Full | code | 50 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 188 | 336 | 582 |
| Full | short_qa | 50 | 43 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 10 | 31 |
| Full | classification | 50 | 38 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 4 |
| P-REAP | math | 100 | 91 | 0 | 2 | 0 | 0 | 2 | 0 | 179 | 308 | 2048 |
| P-REAP | code | 50 | 27 | 0 | 0 | 0 | 0 | 0 | 0 | 121 | 304 | 1231 |
| P-REAP | short_qa | 50 | 39 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 15 | 31 |
| P-REAP | classification | 50 | 39 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 4 | 4 |
| B-zero | math | 100 | 87 | 0 | 0 | 0 | 0 | 0 | 0 | 176 | 310 | 1480 |
| B-zero | code | 50 | 29 | 0 | 1 | 0 | 1 | 1 | 0 | 109 | 323 | 2048 |
| B-zero | short_qa | 50 | 36 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 12 | 31 |
| B-zero | classification | 50 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 4 | 4 |
| B-soup1 | math | 100 | 86 | 0 | 0 | 0 | 0 | 0 | 0 | 176 | 311 | 1864 |
| B-soup1 | code | 50 | 30 | 0 | 2 | 0 | 1 | 2 | 0 | 96 | 296 | 2048 |
| B-soup1 | short_qa | 50 | 36 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 12 | 31 |
| B-soup1 | classification | 50 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 4 | 4 |
| B-soup4-align | math | 100 | 92 | 0 | 0 | 0 | 0 | 0 | 0 | 178 | 307 | 384 |
| B-soup4-align | code | 50 | 28 | 0 | 0 | 0 | 0 | 0 | 0 | 94 | 334 | 661 |
| B-soup4-align | short_qa | 50 | 37 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 11 | 31 |
| B-soup4-align | classification | 50 | 39 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 4 | 4 |

### Paired item-level differences, 50% removed

First arm minus second arm, in points of the family score. Counts of items: both right, only the first right, only the second right, both wrong.

#### math

| first | second | difference | both right | only first | only second | both wrong |
|---|---|---|---|---|---|---|
| B-zero | P-REAP | -4.0 | 85 | 2 | 6 | 7 |
| B-soup1 | B-zero | -1.0 | 86 | 0 | 1 | 13 |
| B-soup4-align | B-zero | +5.0 | 85 | 7 | 2 | 6 |
| B-soup4-align | B-soup1 | +6.0 | 84 | 8 | 2 | 6 |
| B-soup1 | P-REAP | -5.0 | 84 | 2 | 7 | 7 |
| B-soup4-align | P-REAP | +1.0 | 87 | 5 | 4 | 4 |

#### code

| first | second | difference | both right | only first | only second | both wrong |
|---|---|---|---|---|---|---|
| B-zero | P-REAP | +4.0 | 25 | 4 | 2 | 19 |
| B-soup1 | B-zero | +2.0 | 29 | 1 | 0 | 20 |
| B-soup4-align | B-zero | -2.0 | 27 | 1 | 2 | 20 |
| B-soup4-align | B-soup1 | -4.0 | 27 | 1 | 3 | 19 |
| B-soup1 | P-REAP | +6.0 | 25 | 5 | 2 | 18 |
| B-soup4-align | P-REAP | +2.0 | 24 | 4 | 3 | 19 |

#### short_qa

| first | second | difference | both right | only first | only second | both wrong |
|---|---|---|---|---|---|---|
| B-zero | P-REAP | -6.0 | 36 | 0 | 3 | 11 |
| B-soup1 | B-zero | +0.0 | 36 | 0 | 0 | 14 |
| B-soup4-align | B-zero | +2.0 | 36 | 1 | 0 | 13 |
| B-soup4-align | B-soup1 | +2.0 | 36 | 1 | 0 | 13 |
| B-soup1 | P-REAP | -6.0 | 36 | 0 | 3 | 11 |
| B-soup4-align | P-REAP | -4.0 | 36 | 1 | 3 | 10 |

#### classification

| first | second | difference | both right | only first | only second | both wrong |
|---|---|---|---|---|---|---|
| B-zero | P-REAP | +2.0 | 36 | 4 | 3 | 7 |
| B-soup1 | B-zero | +0.0 | 40 | 0 | 0 | 10 |
| B-soup4-align | B-zero | -2.0 | 39 | 0 | 1 | 10 |
| B-soup4-align | B-soup1 | -2.0 | 39 | 0 | 1 | 10 |
| B-soup1 | P-REAP | +2.0 | 36 | 4 | 3 | 7 |
| B-soup4-align | P-REAP | +0.0 | 36 | 3 | 3 | 8 |

### Pooled paired differences, 50% removed

Items pooled over the four families (descriptive, exploratory, not a test of the protocol). The p value is the two-sided exact sign test on the discordant items (only the first right, only the second right), each equally likely under no difference; it has no statistical meaning for this study.

| first | second | items | difference | both right | only first | only second | both wrong | sign test p |
|---|---|---|---|---|---|---|---|---|
| B-zero | P-REAP | 250 | -1.6 | 182 | 10 | 14 | 44 | 0.541 |
| B-soup1 | B-zero | 250 | +0.0 | 191 | 1 | 1 | 57 | 1.000 |
| B-soup4-align | B-zero | 250 | +1.6 | 187 | 9 | 5 | 49 | 0.424 |
| B-soup4-align | B-soup1 | 250 | +1.6 | 186 | 10 | 6 | 48 | 0.454 |
| B-soup1 | P-REAP | 250 | -1.6 | 181 | 11 | 15 | 43 | 0.557 |
| B-soup4-align | P-REAP | 250 | +0.0 | 183 | 13 | 13 | 41 | 1.000 |

### Readings, 50% removed

- reading: P-REAP r50, math: against Full: not interpreted (-8.0); against P-REAP: reference
- reading: P-REAP r50, code: against Full: not interpreted (-26.0); against P-REAP: reference
- reading: P-REAP r50, short_qa: against Full: not interpreted (-8.0); against P-REAP: reference
- reading: P-REAP r50, classification: against Full: holds (+2.0); against P-REAP: reference
- reading: B-zero r50, math: against Full: not interpreted (-12.0); against P-REAP: not interpreted (-4.0)
- reading: B-zero r50, code: against Full: not interpreted (-22.0); against P-REAP: not interpreted (+4.0)
- reading: B-zero r50, short_qa: against Full: not interpreted (-14.0); against P-REAP: not interpreted (-6.0)
- reading: B-zero r50, classification: against Full: holds (+4.0); against P-REAP: not interpreted (+2.0)
- reading: B-soup1 r50, math: against Full: not interpreted (-13.0); against P-REAP: not interpreted (-5.0)
- reading: B-soup1 r50, code: against Full: not interpreted (-20.0); against P-REAP: not interpreted (+6.0)
- reading: B-soup1 r50, short_qa: against Full: not interpreted (-14.0); against P-REAP: not interpreted (-6.0)
- reading: B-soup1 r50, classification: against Full: holds (+4.0); against P-REAP: not interpreted (+2.0)
- reading: B-soup4-align r50, math: against Full: holds (-7.0); against P-REAP: not interpreted (+1.0)
- reading: B-soup4-align r50, code: against Full: not interpreted (-24.0); against P-REAP: not interpreted (+2.0)
- reading: B-soup4-align r50, short_qa: against Full: not interpreted (-12.0); against P-REAP: not interpreted (-4.0)
- reading: B-soup4-align r50, classification: against Full: holds (+2.0); against P-REAP: not interpreted (+0.0)

### Short QA F1, 50% removed (descriptive, not part of the stop rule (A0.36 uses the scoring of Qwen))

Mean over the short QA items of the F1 stored in the records (`aux.f1`, the best token F1 over the reference answers), next to the exact-match family score of the tables above, and the mean over the items of the F1 of the arm minus the F1 of B-zero on the same item. Nothing was rescored.

| arm | mean F1 | mean F1 minus B-zero (paired) |
|---|---|---|
| Full | 0.956 | +0.104 |
| P-REAP | 0.898 | +0.046 |
| B-zero | 0.852 | n/a |
| B-soup1 | 0.852 | +0.000 |
| B-soup4-align | 0.865 | +0.013 |

## Scores at 75% removed

Family score (share of correct items, 0 to 100) and, in brackets, the kept score against Full (100 x arm / Full).

| arm | math | code | short_qa | classification |
|---|---|---|---|---|
| Full | 99.0 (100.0) | 80.0 (100.0) | 86.0 (100.0) | 76.0 (100.0) |
| P-REAP | 64.0 (64.6) | 18.0 (22.5) | 56.0 (65.1) | 54.0 (71.1) |
| B-zero | 59.0 (59.6) | 22.0 (27.5) | 48.0 (55.8) | 48.0 (63.2) |
| B-soup1 | 58.0 (58.6) | 20.0 (25.0) | 48.0 (55.8) | 48.0 (63.2) |
| B-soup4-align | 66.0 (66.7) | 22.0 (27.5) | 54.0 (62.8) | 52.0 (68.4) |

### Items, format failures, cut or repeated answers, 75% removed

| arm | family | items | correct | empty | cut | repeat | unparseable | cut or repeated | of which scored correct | tokens p50 | tokens p90 | tokens max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Full | math | 100 | 99 | 0 | 0 | 0 | 0 | 0 | 0 | 201 | 314 | 481 |
| Full | code | 50 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 188 | 336 | 582 |
| Full | short_qa | 50 | 43 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 10 | 31 |
| Full | classification | 50 | 38 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 4 |
| P-REAP | math | 100 | 64 | 0 | 3 | 1 | 0 | 3 | 0 | 205 | 470 | 2048 |
| P-REAP | code | 50 | 9 | 0 | 4 | 0 | 0 | 4 | 0 | 170 | 705 | 2048 |
| P-REAP | short_qa | 50 | 28 | 0 | 3 | 0 | 0 | 3 | 0 | 5 | 20 | 32 |
| P-REAP | classification | 50 | 27 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 4 |
| B-zero | math | 100 | 59 | 0 | 0 | 0 | 7 | 0 | 0 | 176 | 343 | 642 |
| B-zero | code | 50 | 11 | 0 | 8 | 1 | 0 | 8 | 1 | 113 | 2048 | 2048 |
| B-zero | short_qa | 50 | 24 | 0 | 3 | 0 | 0 | 3 | 0 | 4 | 22 | 32 |
| B-zero | classification | 50 | 24 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 1 |
| B-soup1 | math | 100 | 58 | 0 | 0 | 0 | 7 | 0 | 0 | 171 | 347 | 642 |
| B-soup1 | code | 50 | 10 | 0 | 9 | 2 | 0 | 9 | 0 | 113 | 2048 | 2048 |
| B-soup1 | short_qa | 50 | 24 | 0 | 3 | 0 | 0 | 3 | 0 | 4 | 22 | 32 |
| B-soup1 | classification | 50 | 24 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 1 |
| B-soup4-align | math | 100 | 66 | 0 | 0 | 0 | 4 | 0 | 0 | 187 | 344 | 802 |
| B-soup4-align | code | 50 | 11 | 0 | 5 | 1 | 0 | 5 | 1 | 125 | 517 | 2048 |
| B-soup4-align | short_qa | 50 | 27 | 0 | 2 | 0 | 0 | 2 | 0 | 4 | 18 | 32 |
| B-soup4-align | classification | 50 | 26 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 1 |

### Paired item-level differences, 75% removed

First arm minus second arm, in points of the family score. Counts of items: both right, only the first right, only the second right, both wrong.

#### math

| first | second | difference | both right | only first | only second | both wrong |
|---|---|---|---|---|---|---|
| B-zero | P-REAP | -5.0 | 48 | 11 | 16 | 25 |
| B-soup1 | B-zero | -1.0 | 58 | 0 | 1 | 41 |
| B-soup4-align | B-zero | +7.0 | 51 | 15 | 8 | 26 |
| B-soup4-align | B-soup1 | +8.0 | 51 | 15 | 7 | 27 |
| B-soup1 | P-REAP | -6.0 | 48 | 10 | 16 | 26 |
| B-soup4-align | P-REAP | +2.0 | 55 | 11 | 9 | 25 |

#### code

| first | second | difference | both right | only first | only second | both wrong |
|---|---|---|---|---|---|---|
| B-zero | P-REAP | +4.0 | 7 | 4 | 2 | 37 |
| B-soup1 | B-zero | -2.0 | 10 | 0 | 1 | 39 |
| B-soup4-align | B-zero | +0.0 | 9 | 2 | 2 | 37 |
| B-soup4-align | B-soup1 | +2.0 | 9 | 2 | 1 | 38 |
| B-soup1 | P-REAP | +2.0 | 7 | 3 | 2 | 38 |
| B-soup4-align | P-REAP | +4.0 | 7 | 4 | 2 | 37 |

#### short_qa

| first | second | difference | both right | only first | only second | both wrong |
|---|---|---|---|---|---|---|
| B-zero | P-REAP | -8.0 | 21 | 3 | 7 | 19 |
| B-soup1 | B-zero | +0.0 | 24 | 0 | 0 | 26 |
| B-soup4-align | B-zero | +6.0 | 24 | 3 | 0 | 23 |
| B-soup4-align | B-soup1 | +6.0 | 24 | 3 | 0 | 23 |
| B-soup1 | P-REAP | -8.0 | 21 | 3 | 7 | 19 |
| B-soup4-align | P-REAP | -2.0 | 23 | 4 | 5 | 18 |

#### classification

| first | second | difference | both right | only first | only second | both wrong |
|---|---|---|---|---|---|---|
| B-zero | P-REAP | -6.0 | 21 | 3 | 6 | 20 |
| B-soup1 | B-zero | +0.0 | 24 | 0 | 0 | 26 |
| B-soup4-align | B-zero | +4.0 | 22 | 4 | 2 | 22 |
| B-soup4-align | B-soup1 | +4.0 | 22 | 4 | 2 | 22 |
| B-soup1 | P-REAP | -6.0 | 21 | 3 | 6 | 20 |
| B-soup4-align | P-REAP | -2.0 | 21 | 5 | 6 | 18 |

### Pooled paired differences, 75% removed

Items pooled over the four families (descriptive, exploratory, not a test of the protocol). The p value is the two-sided exact sign test on the discordant items (only the first right, only the second right), each equally likely under no difference; it has no statistical meaning for this study.

| first | second | items | difference | both right | only first | only second | both wrong | sign test p |
|---|---|---|---|---|---|---|---|---|
| B-zero | P-REAP | 250 | -4.0 | 97 | 21 | 31 | 101 | 0.212 |
| B-soup1 | B-zero | 250 | -0.8 | 116 | 0 | 2 | 132 | 0.500 |
| B-soup4-align | B-zero | 250 | +4.8 | 106 | 24 | 12 | 108 | 0.065 |
| B-soup4-align | B-soup1 | 250 | +5.6 | 106 | 24 | 10 | 110 | 0.024 |
| B-soup1 | P-REAP | 250 | -4.8 | 97 | 19 | 31 | 103 | 0.119 |
| B-soup4-align | P-REAP | 250 | +0.8 | 106 | 24 | 22 | 98 | 0.883 |

### Readings, 75% removed

- reading: P-REAP r75, math: against Full: not interpreted (-35.0); against P-REAP: reference
- reading: P-REAP r75, code: against Full: collapses (-62.0); against P-REAP: reference
- reading: P-REAP r75, short_qa: against Full: not interpreted (-30.0); against P-REAP: reference
- reading: P-REAP r75, classification: against Full: not interpreted (-22.0); against P-REAP: reference
- reading: B-zero r75, math: against Full: not interpreted (-40.0); against P-REAP: not interpreted (-5.0)
- reading: B-zero r75, code: against Full: collapses (-58.0); against P-REAP: not interpreted (+4.0)
- reading: B-zero r75, short_qa: against Full: not interpreted (-38.0); against P-REAP: not interpreted (-8.0)
- reading: B-zero r75, classification: against Full: not interpreted (-28.0); against P-REAP: not interpreted (-6.0)
- reading: B-soup1 r75, math: against Full: not interpreted (-41.0); against P-REAP: not interpreted (-6.0)
- reading: B-soup1 r75, code: against Full: collapses (-60.0); against P-REAP: not interpreted (+2.0)
- reading: B-soup1 r75, short_qa: against Full: not interpreted (-38.0); against P-REAP: not interpreted (-8.0)
- reading: B-soup1 r75, classification: against Full: not interpreted (-28.0); against P-REAP: not interpreted (-6.0)
- reading: B-soup4-align r75, math: against Full: not interpreted (-33.0); against P-REAP: not interpreted (+2.0)
- reading: B-soup4-align r75, code: against Full: collapses (-58.0); against P-REAP: not interpreted (+4.0)
- reading: B-soup4-align r75, short_qa: against Full: not interpreted (-32.0); against P-REAP: not interpreted (-2.0)
- reading: B-soup4-align r75, classification: against Full: not interpreted (-24.0); against P-REAP: not interpreted (-2.0)

### Short QA F1, 75% removed (descriptive, not part of the stop rule (A0.36 uses the scoring of Qwen))

Mean over the short QA items of the F1 stored in the records (`aux.f1`, the best token F1 over the reference answers), next to the exact-match family score of the tables above, and the mean over the items of the F1 of the arm minus the F1 of B-zero on the same item. Nothing was rescored.

| arm | mean F1 | mean F1 minus B-zero (paired) |
|---|---|---|
| Full | 0.956 | +0.335 |
| P-REAP | 0.745 | +0.125 |
| B-zero | 0.621 | n/a |
| B-soup1 | 0.621 | +0.000 |
| B-soup4-align | 0.692 | +0.071 |

## Rescoring of the code records in the sandbox

Every code record of these runs was run again in the sandbox (`expert_soup.feas_models_rescore`). The scores above are the stored ones: nothing was corrected, and the author decides what follows.

- Full: no mismatch (stored and rescored 40 correct of 50)
- P-REAP, 50% removed: no mismatch (stored and rescored 27 correct of 50)
- B-zero, 50% removed: no mismatch (stored and rescored 29 correct of 50)
- B-soup1, 50% removed: no mismatch (stored and rescored 30 correct of 50)
- B-soup4-align, 50% removed: no mismatch (stored and rescored 28 correct of 50)
- P-REAP, 75% removed: no mismatch (stored and rescored 9 correct of 50)
- B-zero, 75% removed: no mismatch (stored and rescored 11 correct of 50)
- B-soup1, 75% removed: no mismatch (stored and rescored 10 correct of 50)
- B-soup4-align, 75% removed: no mismatch (stored and rescored 11 correct of 50)

Mismatches in all runs: 0

## Computed sizes

From the shapes of the tensors of the model folder (not measured). P-REAP holds the experts and the router rows it has; a redirect arm keeps every router row and holds the kept experts and its soups (the size of the equivalent assembled folder).

| arm, rate removed | experts per layer | router rows per layer | GiB | of Full |
|---|---|---|---|---|
| Full | 128 | 128 | 16.55 | 100.0% |
| P-REAP, 50% | 64 | 64 | 8.85 | 53.5% |
| B-zero, 50% | 64 | 128 | 8.86 | 53.5% |
| B-soup1, 50% | 65 | 128 | 8.98 | 54.2% |
| B-soup4-align, 50% | 68 | 128 | 9.34 | 56.4% |
| P-REAP, 75% | 32 | 32 | 5.00 | 30.2% |
| B-zero, 75% | 32 | 128 | 5.01 | 30.3% |
| B-soup1, 75% | 33 | 128 | 5.13 | 31.0% |
| B-soup4-align, 75% | 36 | 128 | 5.49 | 33.2% |

## Parity before scoring (I6, A0.31 rule)

- P-REAP.r50: PASS, 3 layers [1, 27, 51]: same experts selected on every token except 0 tokens where the sets differ only at an exact tie (1 tokens have an exact tie at place k), largest differences within 1e-05 of the largest magnitude
- B-zero.r50: PASS, 3 layers [1, 27, 51]: same experts selected on every token except 2 tokens where the sets differ only at an exact tie (3 tokens have an exact tie at place k), largest differences within 1e-05 of the largest magnitude
- B-soup1.r50: PASS, 3 layers [1, 27, 51]: same experts selected on every token except 2 tokens where the sets differ only at an exact tie (3 tokens have an exact tie at place k), largest differences within 1e-05 of the largest magnitude
- B-soup4-align.r50: PASS, 3 layers [1, 27, 51]: same experts selected on every token except 2 tokens where the sets differ only at an exact tie (3 tokens have an exact tie at place k), largest differences within 1e-05 of the largest magnitude
- P-REAP.r75: PASS, 3 layers [1, 27, 51]: same experts selected on every token except 3 tokens where the sets differ only at an exact tie (3 tokens have an exact tie at place k), largest differences within 1e-05 of the largest magnitude
- B-zero.r75: PASS, 3 layers [1, 27, 51]: same experts selected on every token except 2 tokens where the sets differ only at an exact tie (3 tokens have an exact tie at place k), largest differences within 1e-05 of the largest magnitude
- B-soup1.r75: PASS, 3 layers [1, 27, 51]: same experts selected on every token except 2 tokens where the sets differ only at an exact tie (3 tokens have an exact tie at place k), largest differences within 1e-05 of the largest magnitude
- B-soup4-align.r75: PASS, 3 layers [1, 27, 51]: same experts selected on every token except 2 tokens where the sets differ only at an exact tie (3 tokens have an exact tie at place k), largest differences within 1e-05 of the largest magnitude

## Stop rule

A0.36: a reuse arm is B-soup1 or B-soup4-align. If no reuse arm is ahead of B-zero by 8 points or more in at least one family, at either rate, the look on Nemotron ends, and the paper states that the reuse arms add nothing to "answer nothing" on Nemotron either. If one is ahead, that arm and B-zero are rebuilt from a second calibration draw and scored again; the lead is read only if it holds on both draws. The difference is the family score of the arm minus the family score of B-zero at the same rate, in points of the family score. A family has 100, 50, 50, 50 items, so 8 points is 8, 4, 4, 4 items of those families.

- stop rule, B-soup1, 50% removed, math: ahead of B-zero by 8 points or more: no (-1.0)
- stop rule, B-soup1, 50% removed, code: ahead of B-zero by 8 points or more: no (+2.0)
- stop rule, B-soup1, 50% removed, short_qa: ahead of B-zero by 8 points or more: no (+0.0)
- stop rule, B-soup1, 50% removed, classification: ahead of B-zero by 8 points or more: no (+0.0)
- stop rule, B-soup4-align, 50% removed, math: ahead of B-zero by 8 points or more: no (+5.0)
- stop rule, B-soup4-align, 50% removed, code: ahead of B-zero by 8 points or more: no (-2.0)
- stop rule, B-soup4-align, 50% removed, short_qa: ahead of B-zero by 8 points or more: no (+2.0)
- stop rule, B-soup4-align, 50% removed, classification: ahead of B-zero by 8 points or more: no (-2.0)
- stop rule, B-soup1, 75% removed, math: ahead of B-zero by 8 points or more: no (-1.0)
- stop rule, B-soup1, 75% removed, code: ahead of B-zero by 8 points or more: no (-2.0)
- stop rule, B-soup1, 75% removed, short_qa: ahead of B-zero by 8 points or more: no (+0.0)
- stop rule, B-soup1, 75% removed, classification: ahead of B-zero by 8 points or more: no (+0.0)
- stop rule, B-soup4-align, 75% removed, math: ahead of B-zero by 8 points or more: no (+7.0)
- stop rule, B-soup4-align, 75% removed, code: ahead of B-zero by 8 points or more: no (+0.0)
- stop rule, B-soup4-align, 75% removed, short_qa: ahead of B-zero by 8 points or more: no (+6.0)
- stop rule, B-soup4-align, 75% removed, classification: ahead of B-zero by 8 points or more: no (+4.0)

The comparisons with P-REAP, printed as the amendment asks (same form, same threshold, no part of the verdict):

- B-zero, 50% removed, math: ahead of P-REAP by 8 points or more: no (-4.0)
- B-zero, 50% removed, code: ahead of P-REAP by 8 points or more: no (+4.0)
- B-zero, 50% removed, short_qa: ahead of P-REAP by 8 points or more: no (-6.0)
- B-zero, 50% removed, classification: ahead of P-REAP by 8 points or more: no (+2.0)
- B-soup1, 50% removed, math: ahead of P-REAP by 8 points or more: no (-5.0)
- B-soup1, 50% removed, code: ahead of P-REAP by 8 points or more: no (+6.0)
- B-soup1, 50% removed, short_qa: ahead of P-REAP by 8 points or more: no (-6.0)
- B-soup1, 50% removed, classification: ahead of P-REAP by 8 points or more: no (+2.0)
- B-soup4-align, 50% removed, math: ahead of P-REAP by 8 points or more: no (+1.0)
- B-soup4-align, 50% removed, code: ahead of P-REAP by 8 points or more: no (+2.0)
- B-soup4-align, 50% removed, short_qa: ahead of P-REAP by 8 points or more: no (-4.0)
- B-soup4-align, 50% removed, classification: ahead of P-REAP by 8 points or more: no (+0.0)
- B-zero, 75% removed, math: ahead of P-REAP by 8 points or more: no (-5.0)
- B-zero, 75% removed, code: ahead of P-REAP by 8 points or more: no (+4.0)
- B-zero, 75% removed, short_qa: ahead of P-REAP by 8 points or more: no (-8.0)
- B-zero, 75% removed, classification: ahead of P-REAP by 8 points or more: no (-6.0)
- B-soup1, 75% removed, math: ahead of P-REAP by 8 points or more: no (-6.0)
- B-soup1, 75% removed, code: ahead of P-REAP by 8 points or more: no (+2.0)
- B-soup1, 75% removed, short_qa: ahead of P-REAP by 8 points or more: no (-8.0)
- B-soup1, 75% removed, classification: ahead of P-REAP by 8 points or more: no (-6.0)
- B-soup4-align, 75% removed, math: ahead of P-REAP by 8 points or more: no (+2.0)
- B-soup4-align, 75% removed, code: ahead of P-REAP by 8 points or more: no (+4.0)
- B-soup4-align, 75% removed, short_qa: ahead of P-REAP by 8 points or more: no (-2.0)
- B-soup4-align, 75% removed, classification: ahead of P-REAP by 8 points or more: no (-2.0)

stop rule: met
