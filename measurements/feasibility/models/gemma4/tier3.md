# Tier 3 of A0.32: generated answers on Gemma 4 26B A4B, with a stop rule

Exploratory, zero spend: the 250 design items (math 100, code 50, short_qa 50, classification 50), the token limits of the limits file (summary 120, math 2048, code 2048, short_qa 32, classification 8), calibration draw D1 of 96 prompts, one build per arm, no jury. Model `mlx-community/gemma-4-26b-a4b-it-4bit`. The arms are put on the loaded model without an assembler (removed experts excluded by setting their router score to minus infinity before the top-k, soups as extra experts with their own rows); every arm passed the parity check I6 (rule of A0.31) on layers 0, 15 and 29 before it was scored.

## Scores at 50% removed

Family score (share of correct items, 0 to 100) and, in brackets, the kept score against Full (100 x arm / Full).

| arm | math | code | short_qa | classification |
|---|---|---|---|---|
| Full | 98.0 (100.0) | 90.0 (100.0) | 32.0 (100.0) | 82.0 (100.0) |
| P-REAP | 87.0 (88.8) | 50.0 (55.6) | 30.0 (93.8) | 78.0 (95.1) |
| B-zero | 88.0 (89.8) | 46.0 (51.1) | 8.0 (25.0) | 62.0 (75.6) |
| B-soup1 | 86.0 (87.8) | 44.0 (48.9) | 0.0 (0.0) | 56.0 (68.3) |
| B-soup4-align | 92.0 (93.9) | 52.0 (57.8) | 40.0 (125.0) | 80.0 (97.6) |
| S1-avg | 89.0 (90.8) | 50.0 (55.6) | 18.0 (56.2) | 78.0 (95.1) |
| S1-rep | 1.0 (1.0) | 0.0 (0.0) | 0.0 (0.0) | 0.0 (0.0) |
| S1-zero | 90.0 (91.8) | 44.0 (48.9) | 20.0 (62.5) | 78.0 (95.1) |

### Items, format failures, cut or repeated answers, 50% removed

| arm | family | items | correct | empty | cut | repeat | unparseable | cut or repeated | of which scored correct | tokens p50 | tokens p90 | tokens max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Full | math | 100 | 98 | 0 | 0 | 0 | 0 | 0 | 0 | 264 | 393 | 1497 |
| Full | code | 50 | 45 | 0 | 4 | 0 | 0 | 4 | 2 | 298 | 1168 | 2048 |
| Full | short_qa | 50 | 16 | 0 | 1 | 0 | 0 | 1 | 0 | 7 | 17 | 32 |
| Full | classification | 50 | 41 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 3 |
| P-REAP | math | 100 | 87 | 0 | 2 | 0 | 0 | 2 | 0 | 212 | 369 | 2048 |
| P-REAP | code | 50 | 25 | 0 | 20 | 1 | 3 | 20 | 2 | 602 | 2048 | 2048 |
| P-REAP | short_qa | 50 | 15 | 0 | 3 | 0 | 0 | 3 | 0 | 9 | 29 | 32 |
| P-REAP | classification | 50 | 39 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 3 |
| B-zero | math | 100 | 88 | 0 | 6 | 2 | 0 | 6 | 3 | 312 | 657 | 2048 |
| B-zero | code | 50 | 23 | 0 | 44 | 1 | 6 | 44 | 17 | 2048 | 2048 | 2048 |
| B-zero | short_qa | 50 | 4 | 0 | 38 | 0 | 0 | 38 | 0 | 32 | 32 | 32 |
| B-zero | classification | 50 | 31 | 0 | 1 | 0 | 0 | 1 | 0 | 1 | 3 | 8 |
| B-soup1 | math | 100 | 86 | 0 | 4 | 0 | 0 | 4 | 0 | 285 | 482 | 2048 |
| B-soup1 | code | 50 | 22 | 0 | 41 | 4 | 2 | 41 | 17 | 2048 | 2048 | 2048 |
| B-soup1 | short_qa | 50 | 0 | 0 | 39 | 0 | 0 | 39 | 0 | 32 | 32 | 32 |
| B-soup1 | classification | 50 | 28 | 0 | 10 | 0 | 5 | 10 | 0 | 1 | 8 | 8 |
| B-soup4-align | math | 100 | 92 | 0 | 1 | 0 | 0 | 1 | 0 | 224 | 376 | 2048 |
| B-soup4-align | code | 50 | 26 | 0 | 26 | 0 | 0 | 26 | 5 | 2048 | 2048 | 2048 |
| B-soup4-align | short_qa | 50 | 20 | 0 | 6 | 0 | 0 | 6 | 0 | 8 | 32 | 32 |
| B-soup4-align | classification | 50 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 3 |
| S1-avg | math | 100 | 89 | 0 | 3 | 1 | 0 | 3 | 0 | 212 | 335 | 2048 |
| S1-avg | code | 50 | 25 | 0 | 28 | 0 | 5 | 28 | 9 | 2048 | 2048 | 2048 |
| S1-avg | short_qa | 50 | 9 | 1 | 8 | 1 | 0 | 8 | 0 | 14 | 32 | 32 |
| S1-avg | classification | 50 | 39 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 4 |
| S1-rep | math | 100 | 1 | 0 | 100 | 65 | 72 | 100 | 1 | 2048 | 2048 | 2048 |
| S1-rep | code | 50 | 0 | 0 | 50 | 36 | 34 | 50 | 0 | 2048 | 2048 | 2048 |
| S1-rep | short_qa | 50 | 0 | 0 | 50 | 9 | 0 | 50 | 0 | 32 | 32 | 32 |
| S1-rep | classification | 50 | 0 | 0 | 50 | 0 | 50 | 50 | 0 | 8 | 8 | 8 |
| S1-zero | math | 100 | 90 | 0 | 4 | 0 | 0 | 4 | 0 | 212 | 405 | 2048 |
| S1-zero | code | 50 | 22 | 0 | 27 | 0 | 5 | 27 | 5 | 2048 | 2048 | 2048 |
| S1-zero | short_qa | 50 | 10 | 0 | 9 | 0 | 0 | 9 | 0 | 13 | 32 | 32 |
| S1-zero | classification | 50 | 39 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 3 |

### Paired item-level differences, 50% removed

First arm minus second arm, in points of the family score. Counts of items: both right, only the first right, only the second right, both wrong.

#### math

| first | second | difference | both right | only first | only second | both wrong |
|---|---|---|---|---|---|---|
| B-zero | P-REAP | +1.0 | 81 | 7 | 6 | 6 |
| B-soup1 | B-zero | -2.0 | 82 | 4 | 6 | 8 |
| B-soup4-align | B-zero | +4.0 | 86 | 6 | 2 | 6 |
| S1-avg | B-zero | +1.0 | 83 | 6 | 5 | 6 |
| S1-avg | P-REAP | +2.0 | 86 | 3 | 1 | 10 |
| S1-avg | S1-rep | +88.0 | 1 | 88 | 0 | 11 |
| S1-avg | S1-zero | -1.0 | 87 | 2 | 3 | 8 |
| S1-zero | B-zero | +2.0 | 83 | 7 | 5 | 5 |
| S1-zero | P-REAP | +3.0 | 85 | 5 | 2 | 8 |
| B-soup4-align | B-soup1 | +6.0 | 84 | 8 | 2 | 6 |
| B-soup1 | P-REAP | -1.0 | 81 | 5 | 6 | 8 |
| B-soup4-align | P-REAP | +5.0 | 84 | 8 | 3 | 5 |

#### code

| first | second | difference | both right | only first | only second | both wrong |
|---|---|---|---|---|---|---|
| B-zero | P-REAP | -4.0 | 18 | 5 | 7 | 20 |
| B-soup1 | B-zero | -2.0 | 16 | 6 | 7 | 21 |
| B-soup4-align | B-zero | +6.0 | 21 | 5 | 2 | 22 |
| S1-avg | B-zero | +4.0 | 18 | 7 | 5 | 20 |
| S1-avg | P-REAP | +0.0 | 18 | 7 | 7 | 18 |
| S1-avg | S1-rep | +50.0 | 0 | 25 | 0 | 25 |
| S1-avg | S1-zero | +6.0 | 19 | 6 | 3 | 22 |
| S1-zero | B-zero | -2.0 | 16 | 6 | 7 | 21 |
| S1-zero | P-REAP | -6.0 | 19 | 3 | 6 | 22 |
| B-soup4-align | B-soup1 | +8.0 | 17 | 9 | 5 | 19 |
| B-soup1 | P-REAP | -6.0 | 15 | 7 | 10 | 18 |
| B-soup4-align | P-REAP | +2.0 | 21 | 5 | 4 | 20 |

#### short_qa

| first | second | difference | both right | only first | only second | both wrong |
|---|---|---|---|---|---|---|
| B-zero | P-REAP | -22.0 | 2 | 2 | 13 | 33 |
| B-soup1 | B-zero | -8.0 | 0 | 0 | 4 | 46 |
| B-soup4-align | B-zero | +32.0 | 3 | 17 | 1 | 29 |
| S1-avg | B-zero | +10.0 | 2 | 7 | 2 | 39 |
| S1-avg | P-REAP | -12.0 | 7 | 2 | 8 | 33 |
| S1-avg | S1-rep | +18.0 | 0 | 9 | 0 | 41 |
| S1-avg | S1-zero | -2.0 | 6 | 3 | 4 | 37 |
| S1-zero | B-zero | +12.0 | 2 | 8 | 2 | 38 |
| S1-zero | P-REAP | -10.0 | 9 | 1 | 6 | 34 |
| B-soup4-align | B-soup1 | +40.0 | 0 | 20 | 0 | 30 |
| B-soup1 | P-REAP | -30.0 | 0 | 0 | 15 | 35 |
| B-soup4-align | P-REAP | +10.0 | 10 | 10 | 5 | 25 |

#### classification

| first | second | difference | both right | only first | only second | both wrong |
|---|---|---|---|---|---|---|
| B-zero | P-REAP | -16.0 | 30 | 1 | 9 | 10 |
| B-soup1 | B-zero | -6.0 | 23 | 5 | 8 | 14 |
| B-soup4-align | B-zero | +18.0 | 30 | 10 | 1 | 9 |
| S1-avg | B-zero | +16.0 | 30 | 9 | 1 | 10 |
| S1-avg | P-REAP | +0.0 | 39 | 0 | 0 | 11 |
| S1-avg | S1-rep | +78.0 | 0 | 39 | 0 | 11 |
| S1-avg | S1-zero | +0.0 | 39 | 0 | 0 | 11 |
| S1-zero | B-zero | +16.0 | 30 | 9 | 1 | 10 |
| S1-zero | P-REAP | +0.0 | 39 | 0 | 0 | 11 |
| B-soup4-align | B-soup1 | +24.0 | 27 | 13 | 1 | 9 |
| B-soup1 | P-REAP | -22.0 | 27 | 1 | 12 | 10 |
| B-soup4-align | P-REAP | +2.0 | 39 | 1 | 0 | 10 |

### Pooled paired differences, 50% removed

Items pooled over the four families (descriptive, exploratory, not a test of the protocol). The p value is the two-sided exact sign test on the discordant items (only the first right, only the second right), each equally likely under no difference; it has no statistical meaning for this study.

| first | second | items | difference | both right | only first | only second | both wrong | sign test p |
|---|---|---|---|---|---|---|---|---|
| B-zero | P-REAP | 250 | -8.0 | 131 | 15 | 35 | 69 | 0.007 |
| B-soup1 | B-zero | 250 | -4.0 | 121 | 15 | 25 | 89 | 0.154 |
| B-soup4-align | B-zero | 250 | +12.8 | 140 | 38 | 6 | 66 | 0.000 |
| S1-avg | B-zero | 250 | +6.4 | 133 | 29 | 13 | 75 | 0.020 |
| S1-avg | P-REAP | 250 | -1.6 | 150 | 12 | 16 | 72 | 0.572 |
| S1-avg | S1-rep | 250 | +64.4 | 1 | 161 | 0 | 88 | 0.000 |
| S1-avg | S1-zero | 250 | +0.4 | 151 | 11 | 10 | 78 | 1.000 |
| S1-zero | B-zero | 250 | +6.0 | 131 | 30 | 15 | 74 | 0.036 |
| S1-zero | P-REAP | 250 | -2.0 | 152 | 9 | 14 | 75 | 0.405 |
| B-soup4-align | B-soup1 | 250 | +16.8 | 128 | 50 | 8 | 64 | 0.000 |
| B-soup1 | P-REAP | 250 | -12.0 | 123 | 13 | 43 | 71 | 0.000 |
| B-soup4-align | P-REAP | 250 | +4.8 | 154 | 24 | 12 | 60 | 0.065 |

### Readings, 50% removed

- reading: P-REAP r50, math: against Full: not interpreted (-11.0); against P-REAP: reference
- reading: P-REAP r50, code: against Full: not interpreted (-40.0); against P-REAP: reference
- reading: P-REAP r50, short_qa: against Full: holds (-2.0); against P-REAP: reference
- reading: P-REAP r50, classification: against Full: holds (-4.0); against P-REAP: reference
- reading: B-zero r50, math: against Full: not interpreted (-10.0); against P-REAP: not interpreted (+1.0)
- reading: B-zero r50, code: against Full: not interpreted (-44.0); against P-REAP: not interpreted (-4.0)
- reading: B-zero r50, short_qa: against Full: collapses (-24.0); against P-REAP: not interpreted (-22.0)
- reading: B-zero r50, classification: against Full: not interpreted (-20.0); against P-REAP: not interpreted (-16.0)
- reading: B-soup1 r50, math: against Full: not interpreted (-12.0); against P-REAP: not interpreted (-1.0)
- reading: B-soup1 r50, code: against Full: collapses (-46.0); against P-REAP: not interpreted (-6.0)
- reading: B-soup1 r50, short_qa: against Full: collapses (-32.0); against P-REAP: not interpreted (-30.0)
- reading: B-soup1 r50, classification: against Full: not interpreted (-26.0); against P-REAP: not interpreted (-22.0)
- reading: B-soup4-align r50, math: against Full: holds (-6.0); against P-REAP: not interpreted (+5.0)
- reading: B-soup4-align r50, code: against Full: not interpreted (-38.0); against P-REAP: not interpreted (+2.0)
- reading: B-soup4-align r50, short_qa: against Full: holds (+8.0); against P-REAP: not interpreted (+10.0)
- reading: B-soup4-align r50, classification: against Full: holds (-2.0); against P-REAP: not interpreted (+2.0)
- reading: S1-avg r50, math: against Full: not interpreted (-9.0); against P-REAP: not interpreted (+2.0)
- reading: S1-avg r50, code: against Full: not interpreted (-40.0); against P-REAP: not interpreted (+0.0)
- reading: S1-avg r50, short_qa: against Full: not interpreted (-14.0); against P-REAP: not interpreted (-12.0)
- reading: S1-avg r50, classification: against Full: holds (-4.0); against P-REAP: not interpreted (+0.0)
- reading: S1-rep r50, math: against Full: collapses (-97.0); against P-REAP: not interpreted (-86.0)
- reading: S1-rep r50, code: against Full: collapses (-90.0); against P-REAP: not interpreted (-50.0)
- reading: S1-rep r50, short_qa: against Full: collapses (-32.0); against P-REAP: not interpreted (-30.0)
- reading: S1-rep r50, classification: against Full: collapses (-82.0); against P-REAP: not interpreted (-78.0)
- reading: S1-zero r50, math: against Full: not interpreted (-8.0); against P-REAP: not interpreted (+3.0)
- reading: S1-zero r50, code: against Full: collapses (-46.0); against P-REAP: not interpreted (-6.0)
- reading: S1-zero r50, short_qa: against Full: not interpreted (-12.0); against P-REAP: not interpreted (-10.0)
- reading: S1-zero r50, classification: against Full: holds (-4.0); against P-REAP: not interpreted (+0.0)

### Short QA F1, 50% removed (descriptive, not part of the stop rule (A0.32 uses the scoring of Qwen))

Mean over the short QA items of the F1 stored in the records (`aux.f1`, the best token F1 over the reference answers), next to the exact-match family score of the tables above, and the mean over the items of the F1 of the arm minus the F1 of B-zero on the same item. Nothing was rescored.

| arm | mean F1 | mean F1 minus B-zero (paired) |
|---|---|---|
| Full | 0.667 | +0.413 |
| P-REAP | 0.616 | +0.362 |
| B-zero | 0.254 | n/a |
| B-soup1 | 0.195 | -0.059 |
| B-soup4-align | 0.661 | +0.407 |
| S1-avg | 0.530 | +0.276 |
| S1-rep | 0.023 | -0.231 |
| S1-zero | 0.522 | +0.268 |

## Scores at 75% removed

Family score (share of correct items, 0 to 100) and, in brackets, the kept score against Full (100 x arm / Full).

| arm | math | code | short_qa | classification |
|---|---|---|---|---|
| Full | 98.0 (100.0) | 90.0 (100.0) | 32.0 (100.0) | 82.0 (100.0) |
| P-REAP | 15.0 (15.3) | 0.0 (0.0) | 4.0 (12.5) | 20.0 (24.4) |
| B-zero | 1.0 (1.0) | 0.0 (0.0) | 0.0 (0.0) | 4.0 (4.9) |
| B-soup1 | 1.0 (1.0) | 0.0 (0.0) | 0.0 (0.0) | 4.0 (4.9) |
| B-soup4-align | 11.0 (11.2) | 0.0 (0.0) | 0.0 (0.0) | 32.0 (39.0) |

### Items, format failures, cut or repeated answers, 75% removed

| arm | family | items | correct | empty | cut | repeat | unparseable | cut or repeated | of which scored correct | tokens p50 | tokens p90 | tokens max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Full | math | 100 | 98 | 0 | 0 | 0 | 0 | 0 | 0 | 264 | 393 | 1497 |
| Full | code | 50 | 45 | 0 | 4 | 0 | 0 | 4 | 2 | 298 | 1168 | 2048 |
| Full | short_qa | 50 | 16 | 0 | 1 | 0 | 0 | 1 | 0 | 7 | 17 | 32 |
| Full | classification | 50 | 41 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 3 |
| P-REAP | math | 100 | 15 | 0 | 39 | 8 | 1 | 39 | 1 | 267 | 2048 | 2048 |
| P-REAP | code | 50 | 0 | 0 | 50 | 35 | 1 | 50 | 0 | 2048 | 2048 | 2048 |
| P-REAP | short_qa | 50 | 2 | 2 | 27 | 2 | 0 | 27 | 0 | 32 | 32 | 32 |
| P-REAP | classification | 50 | 10 | 2 | 35 | 0 | 35 | 35 | 4 | 8 | 8 | 8 |
| B-zero | math | 100 | 1 | 0 | 85 | 18 | 12 | 85 | 1 | 2048 | 2048 | 2048 |
| B-zero | code | 50 | 0 | 0 | 46 | 25 | 8 | 46 | 0 | 2048 | 2048 | 2048 |
| B-zero | short_qa | 50 | 0 | 0 | 49 | 1 | 0 | 49 | 0 | 32 | 32 | 32 |
| B-zero | classification | 50 | 2 | 0 | 48 | 0 | 38 | 48 | 2 | 8 | 8 | 8 |
| B-soup1 | math | 100 | 1 | 0 | 100 | 40 | 17 | 100 | 1 | 2048 | 2048 | 2048 |
| B-soup1 | code | 50 | 0 | 0 | 50 | 32 | 9 | 50 | 0 | 2048 | 2048 | 2048 |
| B-soup1 | short_qa | 50 | 0 | 0 | 49 | 0 | 0 | 49 | 0 | 32 | 32 | 32 |
| B-soup1 | classification | 50 | 2 | 0 | 49 | 0 | 48 | 49 | 2 | 8 | 8 | 8 |
| B-soup4-align | math | 100 | 11 | 0 | 90 | 13 | 0 | 90 | 8 | 2048 | 2048 | 2048 |
| B-soup4-align | code | 50 | 0 | 0 | 50 | 31 | 0 | 50 | 0 | 2048 | 2048 | 2048 |
| B-soup4-align | short_qa | 50 | 0 | 0 | 43 | 2 | 0 | 43 | 0 | 32 | 32 | 32 |
| B-soup4-align | classification | 50 | 16 | 0 | 30 | 0 | 22 | 30 | 7 | 8 | 8 | 8 |

### Paired item-level differences, 75% removed

First arm minus second arm, in points of the family score. Counts of items: both right, only the first right, only the second right, both wrong.

#### math

| first | second | difference | both right | only first | only second | both wrong |
|---|---|---|---|---|---|---|
| B-zero | P-REAP | -14.0 | 1 | 0 | 14 | 85 |
| B-soup1 | B-zero | +0.0 | 0 | 1 | 1 | 98 |
| B-soup4-align | B-zero | +10.0 | 0 | 11 | 1 | 88 |
| B-soup4-align | B-soup1 | +10.0 | 0 | 11 | 1 | 88 |
| B-soup1 | P-REAP | -14.0 | 1 | 0 | 14 | 85 |
| B-soup4-align | P-REAP | -4.0 | 3 | 8 | 12 | 77 |

#### code

| first | second | difference | both right | only first | only second | both wrong |
|---|---|---|---|---|---|---|
| B-zero | P-REAP | +0.0 | 0 | 0 | 0 | 50 |
| B-soup1 | B-zero | +0.0 | 0 | 0 | 0 | 50 |
| B-soup4-align | B-zero | +0.0 | 0 | 0 | 0 | 50 |
| B-soup4-align | B-soup1 | +0.0 | 0 | 0 | 0 | 50 |
| B-soup1 | P-REAP | +0.0 | 0 | 0 | 0 | 50 |
| B-soup4-align | P-REAP | +0.0 | 0 | 0 | 0 | 50 |

#### short_qa

| first | second | difference | both right | only first | only second | both wrong |
|---|---|---|---|---|---|---|
| B-zero | P-REAP | -4.0 | 0 | 0 | 2 | 48 |
| B-soup1 | B-zero | +0.0 | 0 | 0 | 0 | 50 |
| B-soup4-align | B-zero | +0.0 | 0 | 0 | 0 | 50 |
| B-soup4-align | B-soup1 | +0.0 | 0 | 0 | 0 | 50 |
| B-soup1 | P-REAP | -4.0 | 0 | 0 | 2 | 48 |
| B-soup4-align | P-REAP | -4.0 | 0 | 0 | 2 | 48 |

#### classification

| first | second | difference | both right | only first | only second | both wrong |
|---|---|---|---|---|---|---|
| B-zero | P-REAP | -16.0 | 0 | 2 | 10 | 38 |
| B-soup1 | B-zero | +0.0 | 0 | 2 | 2 | 46 |
| B-soup4-align | B-zero | +28.0 | 1 | 15 | 1 | 33 |
| B-soup4-align | B-soup1 | +28.0 | 0 | 16 | 2 | 32 |
| B-soup1 | P-REAP | -16.0 | 0 | 2 | 10 | 38 |
| B-soup4-align | P-REAP | +12.0 | 3 | 13 | 7 | 27 |

### Pooled paired differences, 75% removed

Items pooled over the four families (descriptive, exploratory, not a test of the protocol). The p value is the two-sided exact sign test on the discordant items (only the first right, only the second right), each equally likely under no difference; it has no statistical meaning for this study.

| first | second | items | difference | both right | only first | only second | both wrong | sign test p |
|---|---|---|---|---|---|---|---|---|
| B-zero | P-REAP | 250 | -9.6 | 1 | 2 | 26 | 221 | 0.000 |
| B-soup1 | B-zero | 250 | +0.0 | 0 | 3 | 3 | 244 | 1.000 |
| B-soup4-align | B-zero | 250 | +9.6 | 1 | 26 | 2 | 221 | 0.000 |
| B-soup4-align | B-soup1 | 250 | +9.6 | 0 | 27 | 3 | 220 | 0.000 |
| B-soup1 | P-REAP | 250 | -9.6 | 1 | 2 | 26 | 221 | 0.000 |
| B-soup4-align | P-REAP | 250 | +0.0 | 6 | 21 | 21 | 202 | 1.000 |

### Readings, 75% removed

- reading: P-REAP r75, math: against Full: collapses (-83.0); against P-REAP: reference
- reading: P-REAP r75, code: against Full: collapses (-90.0); against P-REAP: reference
- reading: P-REAP r75, short_qa: against Full: collapses (-28.0); against P-REAP: reference
- reading: P-REAP r75, classification: against Full: collapses (-62.0); against P-REAP: reference
- reading: B-zero r75, math: against Full: collapses (-97.0); against P-REAP: not interpreted (-14.0)
- reading: B-zero r75, code: against Full: collapses (-90.0); against P-REAP: not interpreted (+0.0)
- reading: B-zero r75, short_qa: against Full: collapses (-32.0); against P-REAP: not interpreted (-4.0)
- reading: B-zero r75, classification: against Full: collapses (-78.0); against P-REAP: not interpreted (-16.0)
- reading: B-soup1 r75, math: against Full: collapses (-97.0); against P-REAP: not interpreted (-14.0)
- reading: B-soup1 r75, code: against Full: collapses (-90.0); against P-REAP: not interpreted (+0.0)
- reading: B-soup1 r75, short_qa: against Full: collapses (-32.0); against P-REAP: not interpreted (-4.0)
- reading: B-soup1 r75, classification: against Full: collapses (-78.0); against P-REAP: not interpreted (-16.0)
- reading: B-soup4-align r75, math: against Full: collapses (-87.0); against P-REAP: not interpreted (-4.0)
- reading: B-soup4-align r75, code: against Full: collapses (-90.0); against P-REAP: not interpreted (+0.0)
- reading: B-soup4-align r75, short_qa: against Full: collapses (-32.0); against P-REAP: not interpreted (-4.0)
- reading: B-soup4-align r75, classification: against Full: collapses (-50.0); against P-REAP: not interpreted (+12.0)

### Short QA F1, 75% removed (descriptive, not part of the stop rule (A0.32 uses the scoring of Qwen))

Mean over the short QA items of the F1 stored in the records (`aux.f1`, the best token F1 over the reference answers), next to the exact-match family score of the tables above, and the mean over the items of the F1 of the arm minus the F1 of B-zero on the same item. Nothing was rescored.

| arm | mean F1 | mean F1 minus B-zero (paired) |
|---|---|---|
| Full | 0.667 | +0.646 |
| P-REAP | 0.282 | +0.261 |
| B-zero | 0.021 | n/a |
| B-soup1 | 0.065 | +0.044 |
| B-soup4-align | 0.174 | +0.153 |

## Computed sizes

From the shapes of the tensors of the model folder (not measured). A stock arm holds the experts and the router rows it has; a redirect arm keeps every router row and holds the kept experts and its soups (the size of the equivalent assembled folder).

| arm, rate removed | experts per layer | router rows per layer | GiB | of Full |
|---|---|---|---|---|
| Full | 128 | 128 | 14.29 | 100.0% |
| P-REAP, 50% | 64 | 64 | 8.30 | 58.1% |
| B-zero, 50% | 64 | 128 | 8.31 | 58.1% |
| B-soup1, 50% | 65 | 128 | 8.40 | 58.8% |
| B-soup4-align, 50% | 68 | 128 | 8.68 | 60.7% |
| S1-avg, 50% | 64 | 64 | 8.30 | 58.1% |
| S1-rep, 50% | 64 | 64 | 8.30 | 58.1% |
| S1-zero, 50% | 64 | 64 | 8.30 | 58.1% |
| P-REAP, 75% | 32 | 32 | 5.31 | 37.1% |
| B-zero, 75% | 32 | 128 | 5.31 | 37.2% |
| B-soup1, 75% | 33 | 128 | 5.41 | 37.9% |
| B-soup4-align, 75% | 36 | 128 | 5.69 | 39.8% |

## Parity before scoring (I6, A0.31 rule)

- P-REAP.r50: PASS, 3 layers [0, 15, 29]: same experts selected on every token except 0 tokens where the sets differ only at an exact tie (0 tokens have an exact tie at place k), largest differences within 1e-05 of the largest magnitude
- B-zero.r50: PASS, 3 layers [0, 15, 29]: same experts selected on every token except 0 tokens where the sets differ only at an exact tie (0 tokens have an exact tie at place k), largest differences within 1e-05 of the largest magnitude
- B-soup1.r50: PASS, 3 layers [0, 15, 29]: same experts selected on every token except 0 tokens where the sets differ only at an exact tie (0 tokens have an exact tie at place k), largest differences within 1e-05 of the largest magnitude
- B-soup4-align.r50: PASS, 3 layers [0, 15, 29]: same experts selected on every token except 0 tokens where the sets differ only at an exact tie (0 tokens have an exact tie at place k), largest differences within 1e-05 of the largest magnitude
- S1-avg.r50: PASS, 3 layers [0, 15, 29]: same experts selected on every token except 0 tokens where the sets differ only at an exact tie (0 tokens have an exact tie at place k), largest differences within 1e-05 of the largest magnitude
- S1-rep.r50: PASS, 3 layers [0, 15, 29]: same experts selected on every token except 0 tokens where the sets differ only at an exact tie (0 tokens have an exact tie at place k), largest differences within 1e-05 of the largest magnitude
- S1-zero.r50: PASS, 3 layers [0, 15, 29]: same experts selected on every token except 0 tokens where the sets differ only at an exact tie (0 tokens have an exact tie at place k), largest differences within 1e-05 of the largest magnitude
- P-REAP.r75: PASS, 3 layers [0, 15, 29]: same experts selected on every token except 0 tokens where the sets differ only at an exact tie (0 tokens have an exact tie at place k), largest differences within 1e-05 of the largest magnitude
- B-zero.r75: PASS, 3 layers [0, 15, 29]: same experts selected on every token except 0 tokens where the sets differ only at an exact tie (0 tokens have an exact tie at place k), largest differences within 1e-05 of the largest magnitude
- B-soup1.r75: PASS, 3 layers [0, 15, 29]: same experts selected on every token except 0 tokens where the sets differ only at an exact tie (0 tokens have an exact tie at place k), largest differences within 1e-05 of the largest magnitude
- B-soup4-align.r75: PASS, 3 layers [0, 15, 29]: same experts selected on every token except 0 tokens where the sets differ only at an exact tie (0 tokens have an exact tie at place k), largest differences within 1e-05 of the largest magnitude

## Stop rule

A0.32: a reuse arm is B-soup1, B-soup4-align, S1-avg. If no reuse arm is ahead of B-zero by 8 points or more in at least one family, at either rate, the look on Gemma ends. If one is ahead, that arm, B-zero (and S1-rep for S1-avg) are rebuilt from a second calibration draw and scored again; the lead is read only if it holds on both draws. The difference is the family score of the arm minus the family score of B-zero at the same rate, in points of the family score. A family has 100, 50, 50, 50 items, so 8 points is 8, 4, 4, 4 items of those families.

- stop rule, B-soup1, 50% removed, math: ahead of B-zero by 8 points or more: no (-2.0)
- stop rule, B-soup1, 50% removed, code: ahead of B-zero by 8 points or more: no (-2.0)
- stop rule, B-soup1, 50% removed, short_qa: ahead of B-zero by 8 points or more: no (-8.0)
- stop rule, B-soup1, 50% removed, classification: ahead of B-zero by 8 points or more: no (-6.0)
- stop rule, B-soup4-align, 50% removed, math: ahead of B-zero by 8 points or more: no (+4.0)
- stop rule, B-soup4-align, 50% removed, code: ahead of B-zero by 8 points or more: no (+6.0)
- stop rule, B-soup4-align, 50% removed, short_qa: ahead of B-zero by 8 points or more: yes (+32.0)
- stop rule, B-soup4-align, 50% removed, classification: ahead of B-zero by 8 points or more: yes (+18.0)
- stop rule, S1-avg, 50% removed, math: ahead of B-zero by 8 points or more: no (+1.0)
- stop rule, S1-avg, 50% removed, code: ahead of B-zero by 8 points or more: no (+4.0)
- stop rule, S1-avg, 50% removed, short_qa: ahead of B-zero by 8 points or more: yes (+10.0)
- stop rule, S1-avg, 50% removed, classification: ahead of B-zero by 8 points or more: yes (+16.0)
- stop rule, B-soup1, 75% removed, math: ahead of B-zero by 8 points or more: no (+0.0)
- stop rule, B-soup1, 75% removed, code: ahead of B-zero by 8 points or more: no (+0.0)
- stop rule, B-soup1, 75% removed, short_qa: ahead of B-zero by 8 points or more: no (+0.0)
- stop rule, B-soup1, 75% removed, classification: ahead of B-zero by 8 points or more: no (+0.0)
- stop rule, B-soup4-align, 75% removed, math: ahead of B-zero by 8 points or more: yes (+10.0)
- stop rule, B-soup4-align, 75% removed, code: ahead of B-zero by 8 points or more: no (+0.0)
- stop rule, B-soup4-align, 75% removed, short_qa: ahead of B-zero by 8 points or more: no (+0.0)
- stop rule, B-soup4-align, 75% removed, classification: ahead of B-zero by 8 points or more: yes (+28.0)

S1-avg against P-REAP and against S1-rep, printed as the amendment asks (same form, same threshold):

- S1-avg, 50% removed, math: ahead of P-REAP by 8 points or more: no (+2.0)
- S1-avg, 50% removed, code: ahead of P-REAP by 8 points or more: no (+0.0)
- S1-avg, 50% removed, short_qa: ahead of P-REAP by 8 points or more: no (-12.0)
- S1-avg, 50% removed, classification: ahead of P-REAP by 8 points or more: no (+0.0)
- S1-avg, 50% removed, math: ahead of S1-rep by 8 points or more: yes (+88.0)
- S1-avg, 50% removed, code: ahead of S1-rep by 8 points or more: yes (+50.0)
- S1-avg, 50% removed, short_qa: ahead of S1-rep by 8 points or more: yes (+18.0)
- S1-avg, 50% removed, classification: ahead of S1-rep by 8 points or more: yes (+78.0)

## A0.33: S1-avg against S1-zero

S1-zero has the kept set, the new row and the gate rule of S1-avg, and a new expert whose weights are all zero. If S1-avg is within 8 points of S1-zero in every family, the lead of S1-avg is credited to the new slot and not to the merged weights, and S1-avg is not rebuilt under the stop rule. If S1-avg is ahead of S1-zero by 8 points or more in a family, S1-avg and S1-zero join the rebuild. Within is read as a difference under 8 points in absolute value.

- A0.33, S1-avg minus S1-zero, math: -1.0 (within 8 points: yes)
- A0.33, S1-avg minus S1-zero, code: +6.0 (within 8 points: yes)
- A0.33, S1-avg minus S1-zero, short_qa: -2.0 (within 8 points: yes)
- A0.33, S1-avg minus S1-zero, classification: +0.0 (within 8 points: yes)

S1-avg within 8 points of S1-zero in every family: yes

The lead of S1-avg is credited to the new slot. S1-avg is not rebuilt.

The second-draw rebuild of A0.32 applies to the arms that led. Its runs are not in this file.

stop rule: not met
