# Feasibility look, Level 2: generated answers on design items

This look is exploratory and supports no claim (A0.17, A0.21, A0.24). 250 design items (math 100, code 50, short_qa 50, classification 50), one calibration pass of 96 prompts (draw D1), one build per arm, 50% of the experts removed, and a second block at 75% removed (64 experts kept) for the arms of A0.24. No validation item and no test item is scored, no jury is used. Greedy decoding, one fixed token limit per family (math 2048, code 2048, short_qa 32, classification 8; provisional; A0.22 raised math from 512 and code from 512, A1 fixes the limits of the study).

Arms at 50%: Full, P-REAP, S1-avg, S1-rep, B-zero, B-const, B-soup1, B-soup4. Kept set and constants come from the Level 1 statistics. P-REAP, S1-avg and S1-rep are assembled 4-bit folders; B-zero, B-const, B-soup1 and B-soup4 are redirect specs installed on the Full model. At 75%: Full, P-REAP, B-zero, B-soup4, same kept set rule, same calibration. The closing round of A0.26 (two recipes in the redirect format, step 1 on the experts) has its own section.

## Reading rule

A0.21: with 250 items, a difference under about 8 points of a family score is not interpreted. The look can say "collapses", "holds" or "ahead by a wide margin", per arm and family. A0.21 does not define the three words. A0.24 accepts the definitions below as the convention of this look. They have no statistical meaning.

- Resolution: 8 points of a family score (A0.21).
- Against Full, d is the arm score minus the Full score. "collapses": d is 8 points or more below zero and the arm keeps under 50% of the Full score. "holds": d is above minus 8. Anything else is "not interpreted".
- Against P-REAP, d is the arm score minus the P-REAP score. "ahead by a wide margin": d is 16 points or more. Anything else is "not interpreted". There is no word for behind; the signed difference is printed.
- A family has 100, 50, 50, 50 items (math, code, short_qa, classification), so 8 points is 8, 4, 4, 4 items of those families.

## Scores

Family score (share of correct items, 0 to 100) and, in brackets, the kept score against Full (100 x arm / Full).

| arm | math | code | short_qa | classification |
|---|---|---|---|---|
| Full | 98.0 (100.0) | 82.0 (100.0) | 74.0 (100.0) | 82.0 (100.0) |
| P-REAP | 97.0 (99.0) | 78.0 (95.1) | 64.0 (86.5) | 80.0 (97.6) |
| S1-avg | 98.0 (100.0) | 78.0 (95.1) | 64.0 (86.5) | 82.0 (100.0) |
| S1-rep | 98.0 (100.0) | 78.0 (95.1) | 64.0 (86.5) | 82.0 (100.0) |
| B-zero | 97.0 (99.0) | 80.0 (97.6) | 68.0 (91.9) | 84.0 (102.4) |
| B-const | 94.0 (95.9) | 78.0 (95.1) | 68.0 (91.9) | 86.0 (104.9) |
| B-soup1 | 96.0 (98.0) | 78.0 (95.1) | 70.0 (94.6) | 86.0 (104.9) |
| B-soup4 | 95.0 (96.9) | 80.0 (97.6) | 64.0 (86.5) | 82.0 (100.0) |

## Items, format failures, cut or repeated answers

Generated tokens per answer: the 50th and 90th percentile by the nearest-rank rule, and the maximum.

| arm | family | items | correct | empty | cut | repeat | unparseable | cut or repeated | of which scored correct | tokens p50 | tokens p90 | tokens max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Full | math | 100 | 98 | 0 | 1 | 0 | 0 | 1 | 0 | 291 | 546 | 2048 |
| Full | code | 50 | 41 | 0 | 2 | 0 | 0 | 2 | 0 | 285 | 685 | 2048 |
| Full | short_qa | 50 | 37 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 12 | 31 |
| Full | classification | 50 | 41 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 3 |
| P-REAP | math | 100 | 97 | 0 | 1 | 0 | 0 | 1 | 0 | 282 | 513 | 2048 |
| P-REAP | code | 50 | 39 | 0 | 3 | 0 | 0 | 3 | 0 | 223 | 1014 | 2048 |
| P-REAP | short_qa | 50 | 32 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 14 | 31 |
| P-REAP | classification | 50 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 3 |
| S1-avg | math | 100 | 98 | 0 | 1 | 0 | 0 | 1 | 0 | 287 | 484 | 2048 |
| S1-avg | code | 50 | 39 | 0 | 4 | 0 | 0 | 4 | 0 | 259 | 951 | 2048 |
| S1-avg | short_qa | 50 | 32 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 14 | 31 |
| S1-avg | classification | 50 | 41 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 3 | 3 |
| S1-rep | math | 100 | 98 | 0 | 1 | 0 | 0 | 1 | 0 | 287 | 484 | 2048 |
| S1-rep | code | 50 | 39 | 0 | 4 | 0 | 0 | 4 | 0 | 259 | 951 | 2048 |
| S1-rep | short_qa | 50 | 32 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 14 | 31 |
| S1-rep | classification | 50 | 41 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 3 | 3 |
| B-zero | math | 100 | 97 | 0 | 1 | 0 | 0 | 1 | 0 | 291 | 525 | 2048 |
| B-zero | code | 50 | 40 | 0 | 4 | 1 | 0 | 4 | 1 | 245 | 772 | 2048 |
| B-zero | short_qa | 50 | 34 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 12 | 19 |
| B-zero | classification | 50 | 42 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 3 | 3 |
| B-const | math | 100 | 94 | 0 | 2 | 0 | 0 | 2 | 0 | 291 | 444 | 2048 |
| B-const | code | 50 | 39 | 0 | 6 | 1 | 0 | 6 | 1 | 268 | 2048 | 2048 |
| B-const | short_qa | 50 | 34 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 14 | 31 |
| B-const | classification | 50 | 43 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 3 | 3 |
| B-soup1 | math | 100 | 96 | 0 | 1 | 0 | 0 | 1 | 0 | 295 | 477 | 2048 |
| B-soup1 | code | 50 | 39 | 0 | 2 | 0 | 0 | 2 | 0 | 247 | 806 | 2048 |
| B-soup1 | short_qa | 50 | 35 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 12 | 19 |
| B-soup1 | classification | 50 | 43 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 3 | 3 |
| B-soup4 | math | 100 | 95 | 0 | 1 | 0 | 0 | 1 | 0 | 295 | 497 | 2048 |
| B-soup4 | code | 50 | 40 | 0 | 3 | 0 | 0 | 3 | 0 | 232 | 473 | 2048 |
| B-soup4 | short_qa | 50 | 32 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 12 | 19 |
| B-soup4 | classification | 50 | 41 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 3 |

## Full at 512 tokens against Full at 2048 tokens

Correct and cut answers of the Full model, same items, at the limits of A0.21 and at the limits of A0.22. The kept scores above use the run at the new limits.

| family | items | old limit | correct at the old limit | cut at the old limit | new limit | correct at the new limit | cut at the new limit |
|---|---|---|---|---|---|---|---|
| math | 100 | 512 | 89 | 12 | 2048 | 98 | 1 |
| code | 50 | 512 | 38 | 6 | 2048 | 41 | 2 |

## Paired item-level differences

First arm minus second arm, in points of the family score. Counts of items: both right, only the first right, only the second right, both wrong.

### math

| first | second | difference | both right | only first | only second | both wrong |
|---|---|---|---|---|---|---|
| B-zero | P-REAP | +0.0 | 97 | 0 | 0 | 3 |
| B-const | P-REAP | -3.0 | 94 | 0 | 3 | 3 |
| B-const | B-zero | -3.0 | 94 | 0 | 3 | 3 |
| S1-avg | S1-rep | +0.0 | 98 | 0 | 0 | 2 |
| S1-avg | P-REAP | +1.0 | 96 | 2 | 1 | 1 |
| B-soup1 | B-zero | -1.0 | 96 | 0 | 1 | 3 |
| B-soup4 | B-zero | -2.0 | 95 | 0 | 2 | 3 |
| B-soup4 | B-soup1 | -1.0 | 94 | 1 | 2 | 3 |
| B-soup1 | B-const | +2.0 | 94 | 2 | 0 | 4 |
| B-soup4 | B-const | +1.0 | 93 | 2 | 1 | 4 |
| B-soup1 | P-REAP | -1.0 | 96 | 0 | 1 | 3 |
| B-soup4 | P-REAP | -2.0 | 95 | 0 | 2 | 3 |

### code

| first | second | difference | both right | only first | only second | both wrong |
|---|---|---|---|---|---|---|
| B-zero | P-REAP | +2.0 | 38 | 2 | 1 | 9 |
| B-const | P-REAP | +0.0 | 37 | 2 | 2 | 9 |
| B-const | B-zero | -2.0 | 38 | 1 | 2 | 9 |
| S1-avg | S1-rep | +0.0 | 39 | 0 | 0 | 11 |
| S1-avg | P-REAP | +0.0 | 38 | 1 | 1 | 10 |
| B-soup1 | B-zero | -2.0 | 38 | 1 | 2 | 9 |
| B-soup4 | B-zero | +0.0 | 39 | 1 | 1 | 9 |
| B-soup4 | B-soup1 | +2.0 | 39 | 1 | 0 | 10 |
| B-soup1 | B-const | +0.0 | 38 | 1 | 1 | 10 |
| B-soup4 | B-const | +2.0 | 39 | 1 | 0 | 10 |
| B-soup1 | P-REAP | +0.0 | 38 | 1 | 1 | 10 |
| B-soup4 | P-REAP | +2.0 | 38 | 2 | 1 | 9 |

### short_qa

| first | second | difference | both right | only first | only second | both wrong |
|---|---|---|---|---|---|---|
| B-zero | P-REAP | +4.0 | 31 | 3 | 1 | 15 |
| B-const | P-REAP | +4.0 | 31 | 3 | 1 | 15 |
| B-const | B-zero | +0.0 | 32 | 2 | 2 | 14 |
| S1-avg | S1-rep | +0.0 | 32 | 0 | 0 | 18 |
| S1-avg | P-REAP | +0.0 | 32 | 0 | 0 | 18 |
| B-soup1 | B-zero | +2.0 | 34 | 1 | 0 | 15 |
| B-soup4 | B-zero | -4.0 | 32 | 0 | 2 | 16 |
| B-soup4 | B-soup1 | -6.0 | 32 | 0 | 3 | 15 |
| B-soup1 | B-const | +2.0 | 33 | 2 | 1 | 14 |
| B-soup4 | B-const | -4.0 | 31 | 1 | 3 | 15 |
| B-soup1 | P-REAP | +6.0 | 32 | 3 | 0 | 15 |
| B-soup4 | P-REAP | +0.0 | 31 | 1 | 1 | 17 |

### classification

| first | second | difference | both right | only first | only second | both wrong |
|---|---|---|---|---|---|---|
| B-zero | P-REAP | +4.0 | 40 | 2 | 0 | 8 |
| B-const | P-REAP | +6.0 | 40 | 3 | 0 | 7 |
| B-const | B-zero | +2.0 | 42 | 1 | 0 | 7 |
| S1-avg | S1-rep | +0.0 | 41 | 0 | 0 | 9 |
| S1-avg | P-REAP | +2.0 | 40 | 1 | 0 | 9 |
| B-soup1 | B-zero | +2.0 | 42 | 1 | 0 | 7 |
| B-soup4 | B-zero | -2.0 | 41 | 0 | 1 | 8 |
| B-soup4 | B-soup1 | -4.0 | 41 | 0 | 2 | 7 |
| B-soup1 | B-const | +0.0 | 43 | 0 | 0 | 7 |
| B-soup4 | B-const | -4.0 | 41 | 0 | 2 | 7 |
| B-soup1 | P-REAP | +6.0 | 40 | 3 | 0 | 7 |
| B-soup4 | P-REAP | +2.0 | 39 | 2 | 1 | 8 |

## Pooled paired differences

Items pooled over the four families (descriptive, exploratory, not a test of the protocol). The p value is the two-sided exact sign test on the discordant items (only the first right, only the second right), each equally likely under no difference; it has no statistical meaning for this study.

| first | second | items | difference | both right | only first | only second | both wrong | sign test p |
|---|---|---|---|---|---|---|---|---|
| B-zero | P-REAP | 250 | +2.0 | 206 | 7 | 2 | 35 | 0.180 |
| B-const | P-REAP | 250 | +0.8 | 202 | 8 | 6 | 34 | 0.791 |
| B-const | B-zero | 250 | -1.2 | 206 | 4 | 7 | 33 | 0.549 |
| S1-avg | S1-rep | 250 | +0.0 | 210 | 0 | 0 | 40 | 1.000 |
| S1-avg | P-REAP | 250 | +0.8 | 206 | 4 | 2 | 38 | 0.688 |
| B-soup1 | B-zero | 250 | +0.0 | 210 | 3 | 3 | 34 | 1.000 |
| B-soup4 | B-zero | 250 | -2.0 | 207 | 1 | 6 | 36 | 0.125 |
| B-soup4 | B-soup1 | 250 | -2.0 | 206 | 2 | 7 | 35 | 0.180 |
| B-soup1 | B-const | 250 | +1.2 | 208 | 5 | 2 | 35 | 0.453 |
| B-soup4 | B-const | 250 | -0.8 | 204 | 4 | 6 | 36 | 0.754 |
| B-soup1 | P-REAP | 250 | +2.0 | 206 | 7 | 2 | 35 | 0.180 |
| B-soup4 | P-REAP | 250 | +0.0 | 203 | 5 | 5 | 37 | 1.000 |

## Readings

One line per arm and family, with the words of A0.21 and the signed differences in points of the family score.

- reading: P-REAP, math: against Full: holds (-1.0); against P-REAP: reference
- reading: P-REAP, code: against Full: holds (-4.0); against P-REAP: reference
- reading: P-REAP, short_qa: against Full: not interpreted (-10.0); against P-REAP: reference
- reading: P-REAP, classification: against Full: holds (-2.0); against P-REAP: reference
- reading: S1-avg, math: against Full: holds (+0.0); against P-REAP: not interpreted (+1.0)
- reading: S1-avg, code: against Full: holds (-4.0); against P-REAP: not interpreted (+0.0)
- reading: S1-avg, short_qa: against Full: not interpreted (-10.0); against P-REAP: not interpreted (+0.0)
- reading: S1-avg, classification: against Full: holds (+0.0); against P-REAP: not interpreted (+2.0)
- reading: S1-rep, math: against Full: holds (+0.0); against P-REAP: not interpreted (+1.0)
- reading: S1-rep, code: against Full: holds (-4.0); against P-REAP: not interpreted (+0.0)
- reading: S1-rep, short_qa: against Full: not interpreted (-10.0); against P-REAP: not interpreted (+0.0)
- reading: S1-rep, classification: against Full: holds (+0.0); against P-REAP: not interpreted (+2.0)
- reading: B-zero, math: against Full: holds (-1.0); against P-REAP: not interpreted (+0.0)
- reading: B-zero, code: against Full: holds (-2.0); against P-REAP: not interpreted (+2.0)
- reading: B-zero, short_qa: against Full: holds (-6.0); against P-REAP: not interpreted (+4.0)
- reading: B-zero, classification: against Full: holds (+2.0); against P-REAP: not interpreted (+4.0)
- reading: B-const, math: against Full: holds (-4.0); against P-REAP: not interpreted (-3.0)
- reading: B-const, code: against Full: holds (-4.0); against P-REAP: not interpreted (+0.0)
- reading: B-const, short_qa: against Full: holds (-6.0); against P-REAP: not interpreted (+4.0)
- reading: B-const, classification: against Full: holds (+4.0); against P-REAP: not interpreted (+6.0)
- reading: B-soup1, math: against Full: holds (-2.0); against P-REAP: not interpreted (-1.0)
- reading: B-soup1, code: against Full: holds (-4.0); against P-REAP: not interpreted (+0.0)
- reading: B-soup1, short_qa: against Full: holds (-4.0); against P-REAP: not interpreted (+6.0)
- reading: B-soup1, classification: against Full: holds (+4.0); against P-REAP: not interpreted (+6.0)
- reading: B-soup4, math: against Full: holds (-3.0); against P-REAP: not interpreted (-2.0)
- reading: B-soup4, code: against Full: holds (-2.0); against P-REAP: not interpreted (+2.0)
- reading: B-soup4, short_qa: against Full: not interpreted (-10.0); against P-REAP: not interpreted (+0.0)
- reading: B-soup4, classification: against Full: holds (+0.0); against P-REAP: not interpreted (+2.0)

## Checks

- I2, the two Full runs at the old limits (A0.22, `soup_eval same`): identical, no output differs, math 100 items, code 50 items, short_qa 50 items, classification 50 items.
- P-REAP: I7 PASS (61440 packed tensors of the kept experts are identical in 40 layers); the assembler compared 61440 kept tensors with a fresh quantization of the vendor tensors; folder 9.72 GiB.
- S1-avg: I7 PASS (60960 packed tensors of the kept experts are identical in 40 layers); the assembler compared 60960 kept tensors with a fresh quantization of the vendor tensors; folder 9.72 GiB.
- S1-rep: I7 PASS (60960 packed tensors of the kept experts are identical in 40 layers); the assembler compared 60960 kept tensors with a fresh quantization of the vendor tensors; folder 9.72 GiB.

## 75% removed (64 experts kept)

Same Full run, same items, same limits. Kept scores are against that Full run. The reference of the readings is P-REAP at 75%.

### Scores at 75%

| arm | math | code | short_qa | classification |
|---|---|---|---|---|
| Full | 98.0 (100.0) | 82.0 (100.0) | 74.0 (100.0) | 82.0 (100.0) |
| P-REAP | 94.0 (95.9) | 60.0 (73.2) | 56.0 (75.7) | 80.0 (97.6) |
| B-zero | 91.0 (92.9) | 60.0 (73.2) | 52.0 (70.3) | 62.0 (75.6) |
| B-soup4 | 92.0 (93.9) | 54.0 (65.9) | 52.0 (70.3) | 62.0 (75.6) |

### Items, format failures, cut or repeated answers at 75%

| arm | family | items | correct | empty | cut | repeat | unparseable | cut or repeated | of which scored correct | tokens p50 | tokens p90 | tokens max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Full | math | 100 | 98 | 0 | 1 | 0 | 0 | 1 | 0 | 291 | 546 | 2048 |
| Full | code | 50 | 41 | 0 | 2 | 0 | 0 | 2 | 0 | 285 | 685 | 2048 |
| Full | short_qa | 50 | 37 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 12 | 31 |
| Full | classification | 50 | 41 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 3 |
| P-REAP | math | 100 | 94 | 0 | 2 | 0 | 0 | 2 | 0 | 231 | 424 | 2048 |
| P-REAP | code | 50 | 30 | 0 | 13 | 0 | 8 | 13 | 0 | 352 | 2048 | 2048 |
| P-REAP | short_qa | 50 | 28 | 0 | 2 | 0 | 0 | 2 | 0 | 5 | 19 | 32 |
| P-REAP | classification | 50 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 3 | 3 |
| B-zero | math | 100 | 91 | 0 | 0 | 0 | 0 | 0 | 0 | 263 | 416 | 951 |
| B-zero | code | 50 | 30 | 0 | 9 | 0 | 5 | 9 | 0 | 277 | 2048 | 2048 |
| B-zero | short_qa | 50 | 26 | 0 | 2 | 0 | 0 | 2 | 0 | 6 | 21 | 32 |
| B-zero | classification | 50 | 31 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 3 |
| B-soup4 | math | 100 | 92 | 0 | 0 | 0 | 0 | 0 | 0 | 269 | 395 | 930 |
| B-soup4 | code | 50 | 27 | 0 | 11 | 0 | 8 | 11 | 0 | 278 | 2048 | 2048 |
| B-soup4 | short_qa | 50 | 26 | 0 | 2 | 0 | 0 | 2 | 0 | 6 | 21 | 32 |
| B-soup4 | classification | 50 | 31 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 1 |

### Paired item-level differences at 75%

First arm minus second arm, in points of the family score. Counts of items: both right, only the first right, only the second right, both wrong.

#### math

| first | second | difference | both right | only first | only second | both wrong |
|---|---|---|---|---|---|---|
| B-zero | P-REAP | -3.0 | 88 | 3 | 6 | 3 |
| B-soup4 | B-zero | +1.0 | 89 | 3 | 2 | 6 |
| B-soup4 | P-REAP | -2.0 | 88 | 4 | 6 | 2 |

#### code

| first | second | difference | both right | only first | only second | both wrong |
|---|---|---|---|---|---|---|
| B-zero | P-REAP | +0.0 | 27 | 3 | 3 | 17 |
| B-soup4 | B-zero | -6.0 | 26 | 1 | 4 | 19 |
| B-soup4 | P-REAP | -6.0 | 25 | 2 | 5 | 18 |

#### short_qa

| first | second | difference | both right | only first | only second | both wrong |
|---|---|---|---|---|---|---|
| B-zero | P-REAP | -4.0 | 25 | 1 | 3 | 21 |
| B-soup4 | B-zero | +0.0 | 26 | 0 | 0 | 24 |
| B-soup4 | P-REAP | -4.0 | 25 | 1 | 3 | 21 |

#### classification

| first | second | difference | both right | only first | only second | both wrong |
|---|---|---|---|---|---|---|
| B-zero | P-REAP | -18.0 | 30 | 1 | 10 | 9 |
| B-soup4 | B-zero | +0.0 | 30 | 1 | 1 | 18 |
| B-soup4 | P-REAP | -18.0 | 29 | 2 | 11 | 8 |

### Pooled paired differences at 75%

Items pooled over the four families (descriptive, exploratory, not a test of the protocol). The p value is the two-sided exact sign test on the discordant items (only the first right, only the second right), each equally likely under no difference; it has no statistical meaning for this study.

| first | second | items | difference | both right | only first | only second | both wrong | sign test p |
|---|---|---|---|---|---|---|---|---|
| B-zero | P-REAP | 250 | -5.6 | 170 | 8 | 22 | 50 | 0.016 |
| B-soup4 | B-zero | 250 | -0.8 | 171 | 5 | 7 | 67 | 0.774 |
| B-soup4 | P-REAP | 250 | -6.4 | 167 | 9 | 25 | 49 | 0.009 |

### Readings at 75%

- reading: P-REAP at 75%, math: against Full: holds (-4.0); against P-REAP: reference
- reading: P-REAP at 75%, code: against Full: not interpreted (-22.0); against P-REAP: reference
- reading: P-REAP at 75%, short_qa: against Full: not interpreted (-18.0); against P-REAP: reference
- reading: P-REAP at 75%, classification: against Full: holds (-2.0); against P-REAP: reference
- reading: B-zero at 75%, math: against Full: holds (-7.0); against P-REAP: not interpreted (-3.0)
- reading: B-zero at 75%, code: against Full: not interpreted (-22.0); against P-REAP: not interpreted (+0.0)
- reading: B-zero at 75%, short_qa: against Full: not interpreted (-22.0); against P-REAP: not interpreted (-4.0)
- reading: B-zero at 75%, classification: against Full: not interpreted (-20.0); against P-REAP: not interpreted (-18.0)
- reading: B-soup4 at 75%, math: against Full: holds (-6.0); against P-REAP: not interpreted (-2.0)
- reading: B-soup4 at 75%, code: against Full: not interpreted (-28.0); against P-REAP: not interpreted (-6.0)
- reading: B-soup4 at 75%, short_qa: against Full: not interpreted (-22.0); against P-REAP: not interpreted (-4.0)
- reading: B-soup4 at 75%, classification: against Full: not interpreted (-20.0); against P-REAP: not interpreted (-18.0)

- P-REAP at 75%: I7 PASS (30720 packed tensors of the kept experts are identical in 40 layers); the assembler compared 30720 kept tensors with a fresh quantization of the vendor tensors; folder 5.49 GiB.

## Closing round (A0.26)

Exploratory, same rules as A0.17, A0.21 and A0.24: the 250 design items, calibration draw D1 of 96 prompts, one build per arm, the token limits of A0.22. Step 1 asks whether similar experts exist and needs no generated answer. Step 2 scores two recipes in the redirect format, B-soup4-TIES and B-soup4-align, at 50% and at 75% removed. Each has the kept set and the four groups of B-soup4 at the same rate; only the recipe differs. Full, P-REAP, B-zero and B-soup4 are the runs shown above, not rerun.

### Scores at 50% removed

Family score (share of correct items, 0 to 100) and, in brackets, the kept score against Full (100 x arm / Full).

| arm | math | code | short_qa | classification |
|---|---|---|---|---|
| Full | 98.0 (100.0) | 82.0 (100.0) | 74.0 (100.0) | 82.0 (100.0) |
| P-REAP | 97.0 (99.0) | 78.0 (95.1) | 64.0 (86.5) | 80.0 (97.6) |
| B-zero | 97.0 (99.0) | 80.0 (97.6) | 68.0 (91.9) | 84.0 (102.4) |
| B-soup4 | 95.0 (96.9) | 80.0 (97.6) | 64.0 (86.5) | 82.0 (100.0) |
| B-soup4-TIES | 0.0 (0.0) | 0.0 (0.0) | 0.0 (0.0) | 0.0 (0.0) |
| B-soup4-align | 95.0 (96.9) | 80.0 (97.6) | 66.0 (89.2) | 82.0 (100.0) |

### Scores at 75% removed

Family score (share of correct items, 0 to 100) and, in brackets, the kept score against Full (100 x arm / Full).

| arm | math | code | short_qa | classification |
|---|---|---|---|---|
| Full | 98.0 (100.0) | 82.0 (100.0) | 74.0 (100.0) | 82.0 (100.0) |
| P-REAP | 94.0 (95.9) | 60.0 (73.2) | 56.0 (75.7) | 80.0 (97.6) |
| B-zero | 91.0 (92.9) | 60.0 (73.2) | 52.0 (70.3) | 62.0 (75.6) |
| B-soup4 | 92.0 (93.9) | 54.0 (65.9) | 52.0 (70.3) | 62.0 (75.6) |
| B-soup4-TIES | 2.0 (2.0) | 0.0 (0.0) | 0.0 (0.0) | 0.0 (0.0) |
| B-soup4-align | 93.0 (94.9) | 54.0 (65.9) | 52.0 (70.3) | 66.0 (80.5) |

### Items, format failures, cut or repeated answers

The two new arms. The other arms are in the tables above.

#### 50% removed

| arm | family | items | correct | empty | cut | repeat | unparseable | cut or repeated | of which scored correct | tokens p50 | tokens p90 | tokens max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B-soup4-TIES | math | 100 | 0 | 3 | 0 | 0 | 9 | 0 | 0 | 49 | 268 | 756 |
| B-soup4-TIES | code | 50 | 0 | 1 | 0 | 0 | 50 | 0 | 0 | 75 | 247 | 743 |
| B-soup4-TIES | short_qa | 50 | 0 | 1 | 37 | 0 | 0 | 37 | 0 | 32 | 32 | 32 |
| B-soup4-TIES | classification | 50 | 0 | 1 | 44 | 0 | 50 | 44 | 0 | 8 | 8 | 8 |
| B-soup4-align | math | 100 | 95 | 0 | 1 | 0 | 0 | 1 | 0 | 298 | 491 | 2048 |
| B-soup4-align | code | 50 | 40 | 0 | 2 | 0 | 0 | 2 | 0 | 238 | 784 | 2048 |
| B-soup4-align | short_qa | 50 | 33 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 14 | 31 |
| B-soup4-align | classification | 50 | 41 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 3 |

#### 75% removed

| arm | family | items | correct | empty | cut | repeat | unparseable | cut or repeated | of which scored correct | tokens p50 | tokens p90 | tokens max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B-soup4-TIES | math | 100 | 2 | 2 | 0 | 0 | 4 | 0 | 0 | 94 | 416 | 946 |
| B-soup4-TIES | code | 50 | 0 | 1 | 0 | 0 | 50 | 0 | 0 | 89 | 280 | 666 |
| B-soup4-TIES | short_qa | 50 | 0 | 2 | 41 | 0 | 0 | 41 | 0 | 32 | 32 | 32 |
| B-soup4-TIES | classification | 50 | 0 | 0 | 45 | 0 | 50 | 45 | 0 | 8 | 8 | 8 |
| B-soup4-align | math | 100 | 93 | 0 | 0 | 0 | 0 | 0 | 0 | 263 | 406 | 871 |
| B-soup4-align | code | 50 | 27 | 0 | 13 | 2 | 6 | 13 | 0 | 278 | 2048 | 2048 |
| B-soup4-align | short_qa | 50 | 26 | 0 | 1 | 0 | 0 | 1 | 0 | 6 | 21 | 32 |
| B-soup4-align | classification | 50 | 33 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 3 |

### Paired item-level differences

#### 50% removed

First arm minus second arm, in points of the family score. Counts of items: both right, only the first right, only the second right, both wrong.

##### math

| first | second | difference | both right | only first | only second | both wrong |
|---|---|---|---|---|---|---|
| B-soup4-TIES | B-zero | -97.0 | 0 | 0 | 97 | 3 |
| B-soup4-TIES | B-soup4 | -95.0 | 0 | 0 | 95 | 5 |
| B-soup4-TIES | P-REAP | -97.0 | 0 | 0 | 97 | 3 |
| B-soup4-align | B-zero | -2.0 | 95 | 0 | 2 | 3 |
| B-soup4-align | B-soup4 | +0.0 | 94 | 1 | 1 | 4 |
| B-soup4-align | P-REAP | -2.0 | 95 | 0 | 2 | 3 |

##### code

| first | second | difference | both right | only first | only second | both wrong |
|---|---|---|---|---|---|---|
| B-soup4-TIES | B-zero | -80.0 | 0 | 0 | 40 | 10 |
| B-soup4-TIES | B-soup4 | -80.0 | 0 | 0 | 40 | 10 |
| B-soup4-TIES | P-REAP | -78.0 | 0 | 0 | 39 | 11 |
| B-soup4-align | B-zero | +0.0 | 39 | 1 | 1 | 9 |
| B-soup4-align | B-soup4 | +0.0 | 38 | 2 | 2 | 8 |
| B-soup4-align | P-REAP | +2.0 | 39 | 1 | 0 | 10 |

##### short_qa

| first | second | difference | both right | only first | only second | both wrong |
|---|---|---|---|---|---|---|
| B-soup4-TIES | B-zero | -68.0 | 0 | 0 | 34 | 16 |
| B-soup4-TIES | B-soup4 | -64.0 | 0 | 0 | 32 | 18 |
| B-soup4-TIES | P-REAP | -64.0 | 0 | 0 | 32 | 18 |
| B-soup4-align | B-zero | -2.0 | 33 | 0 | 1 | 16 |
| B-soup4-align | B-soup4 | +2.0 | 32 | 1 | 0 | 17 |
| B-soup4-align | P-REAP | +2.0 | 31 | 2 | 1 | 16 |

##### classification

| first | second | difference | both right | only first | only second | both wrong |
|---|---|---|---|---|---|---|
| B-soup4-TIES | B-zero | -84.0 | 0 | 0 | 42 | 8 |
| B-soup4-TIES | B-soup4 | -82.0 | 0 | 0 | 41 | 9 |
| B-soup4-TIES | P-REAP | -80.0 | 0 | 0 | 40 | 10 |
| B-soup4-align | B-zero | -2.0 | 41 | 0 | 1 | 8 |
| B-soup4-align | B-soup4 | +0.0 | 41 | 0 | 0 | 9 |
| B-soup4-align | P-REAP | +2.0 | 39 | 2 | 1 | 8 |

#### 75% removed

First arm minus second arm, in points of the family score. Counts of items: both right, only the first right, only the second right, both wrong.

##### math

| first | second | difference | both right | only first | only second | both wrong |
|---|---|---|---|---|---|---|
| B-soup4-TIES | B-zero | -89.0 | 2 | 0 | 89 | 9 |
| B-soup4-TIES | B-soup4 | -90.0 | 2 | 0 | 90 | 8 |
| B-soup4-TIES | P-REAP | -92.0 | 2 | 0 | 92 | 6 |
| B-soup4-align | B-zero | +2.0 | 89 | 4 | 2 | 5 |
| B-soup4-align | B-soup4 | +1.0 | 91 | 2 | 1 | 6 |
| B-soup4-align | P-REAP | -1.0 | 89 | 4 | 5 | 2 |

##### code

| first | second | difference | both right | only first | only second | both wrong |
|---|---|---|---|---|---|---|
| B-soup4-TIES | B-zero | -60.0 | 0 | 0 | 30 | 20 |
| B-soup4-TIES | B-soup4 | -54.0 | 0 | 0 | 27 | 23 |
| B-soup4-TIES | P-REAP | -60.0 | 0 | 0 | 30 | 20 |
| B-soup4-align | B-zero | -6.0 | 27 | 0 | 3 | 20 |
| B-soup4-align | B-soup4 | +0.0 | 24 | 3 | 3 | 20 |
| B-soup4-align | P-REAP | -6.0 | 25 | 2 | 5 | 18 |

##### short_qa

| first | second | difference | both right | only first | only second | both wrong |
|---|---|---|---|---|---|---|
| B-soup4-TIES | B-zero | -52.0 | 0 | 0 | 26 | 24 |
| B-soup4-TIES | B-soup4 | -52.0 | 0 | 0 | 26 | 24 |
| B-soup4-TIES | P-REAP | -56.0 | 0 | 0 | 28 | 22 |
| B-soup4-align | B-zero | +0.0 | 26 | 0 | 0 | 24 |
| B-soup4-align | B-soup4 | +0.0 | 26 | 0 | 0 | 24 |
| B-soup4-align | P-REAP | -4.0 | 25 | 1 | 3 | 21 |

##### classification

| first | second | difference | both right | only first | only second | both wrong |
|---|---|---|---|---|---|---|
| B-soup4-TIES | B-zero | -62.0 | 0 | 0 | 31 | 19 |
| B-soup4-TIES | B-soup4 | -62.0 | 0 | 0 | 31 | 19 |
| B-soup4-TIES | P-REAP | -80.0 | 0 | 0 | 40 | 10 |
| B-soup4-align | B-zero | +4.0 | 31 | 2 | 0 | 17 |
| B-soup4-align | B-soup4 | +4.0 | 31 | 2 | 0 | 17 |
| B-soup4-align | P-REAP | -14.0 | 31 | 2 | 9 | 8 |

### Pooled paired differences

#### 50% removed

Items pooled over the four families (descriptive, exploratory, not a test of the protocol). The p value is the two-sided exact sign test on the discordant items (only the first right, only the second right), each equally likely under no difference; it has no statistical meaning for this study.

| first | second | items | difference | both right | only first | only second | both wrong | sign test p |
|---|---|---|---|---|---|---|---|---|
| B-soup4-TIES | B-zero | 250 | -85.2 | 0 | 0 | 213 | 37 | 0.000 |
| B-soup4-TIES | B-soup4 | 250 | -83.2 | 0 | 0 | 208 | 42 | 0.000 |
| B-soup4-TIES | P-REAP | 250 | -83.2 | 0 | 0 | 208 | 42 | 0.000 |
| B-soup4-align | B-zero | 250 | -1.6 | 208 | 1 | 5 | 36 | 0.219 |
| B-soup4-align | B-soup4 | 250 | +0.4 | 205 | 4 | 3 | 38 | 1.000 |
| B-soup4-align | P-REAP | 250 | +0.4 | 204 | 5 | 4 | 37 | 1.000 |

#### 75% removed

Items pooled over the four families (descriptive, exploratory, not a test of the protocol). The p value is the two-sided exact sign test on the discordant items (only the first right, only the second right), each equally likely under no difference; it has no statistical meaning for this study.

| first | second | items | difference | both right | only first | only second | both wrong | sign test p |
|---|---|---|---|---|---|---|---|---|
| B-soup4-TIES | B-zero | 250 | -70.4 | 2 | 0 | 176 | 72 | 0.000 |
| B-soup4-TIES | B-soup4 | 250 | -69.6 | 2 | 0 | 174 | 74 | 0.000 |
| B-soup4-TIES | P-REAP | 250 | -76.0 | 2 | 0 | 190 | 58 | 0.000 |
| B-soup4-align | B-zero | 250 | +0.4 | 173 | 6 | 5 | 66 | 1.000 |
| B-soup4-align | B-soup4 | 250 | +1.2 | 172 | 7 | 4 | 67 | 0.549 |
| B-soup4-align | P-REAP | 250 | -5.2 | 170 | 9 | 22 | 49 | 0.029 |

### Step 1: do similar experts exist?

No generated answer. The cosine of A0.3 between the outputs of every pair of the 256 experts of a layer on the probe (32640 pairs per layer), 40 layers, 1305600 pairs pooled. Percentiles by linear interpolation. The co-selected variant uses the probe tokens whose top-8 holds both experts of the pair, for the pairs that have at least 20 such tokens. Per layer values, and the ten highest pairs of each layer: `feasibility/level2/pairs.txt` and `pairs.json`, written by `expert_soup.feas_pairs`.

| pairs | n | max | p99 | p99.9 | at or above 0.1 | at or above 0.2 | at or above 0.5 |
|---|---|---|---|---|---|---|---|
| all pairs, pooled | 1305600 | 0.5212 | 0.0543 | 0.1676 | 5547 | 599 | 1 |
| co-selected pairs, pooled (at least 20 tokens) | 14919 | 0.5185 | 0.2295 | 0.3592 | 911 | 245 | 2 |

similar pairs (cosine at or above 0.5): 1 of 1305600 pairs on all probe tokens, in 1 layers; 2 of 14919 co-selected pairs, in 2 layers.

The ten highest pairs, pooled, on all probe tokens. The last two columns give the frequency rank of each member in its layer (1 is the most selected) and whether REAP keeps or removes it at 50%.

| rank | layer | experts | cosine | member 1: rank (REAP) | member 2: rank (REAP) |
|---|---|---|---|---|---|
| 1 | 39 | 62, 116 | 0.5212 | 18 (kept) | 90 (kept) |
| 2 | 39 | 13, 116 | 0.4242 | 11 (kept) | 90 (kept) |
| 3 | 39 | 13, 62 | 0.4110 | 11 (kept) | 18 (kept) |
| 4 | 39 | 62, 92 | 0.4074 | 18 (kept) | 8 (kept) |
| 5 | 39 | 116, 130 | 0.3994 | 90 (kept) | 201 (kept) |
| 6 | 39 | 62, 145 | 0.3872 | 18 (kept) | 39 (kept) |
| 7 | 39 | 92, 116 | 0.3869 | 8 (kept) | 90 (kept) |
| 8 | 39 | 13, 145 | 0.3848 | 11 (kept) | 39 (kept) |
| 9 | 39 | 62, 130 | 0.3822 | 18 (kept) | 201 (kept) |
| 10 | 39 | 116, 145 | 0.3799 | 90 (kept) | 39 (kept) |

The ten highest pairs, pooled, among the co-selected pairs (cosine on the co-selected tokens).

| rank | layer | experts | cosine | member 1: rank (REAP) | member 2: rank (REAP) |
|---|---|---|---|---|---|
| 1 | 18 | 174, 201 | 0.5185 | 142 (kept) | 126 (removed) |
| 2 | 39 | 62, 116 | 0.5015 | 18 (kept) | 90 (kept) |
| 3 | 0 | 78, 136 | 0.4855 | 107 (kept) | 11 (kept) |
| 4 | 39 | 96, 110 | 0.4043 | 126 (kept) | 26 (kept) |
| 5 | 39 | 30, 62 | 0.4017 | 41 (kept) | 18 (kept) |
| 6 | 0 | 229, 249 | 0.4004 | 147 (kept) | 120 (kept) |
| 7 | 0 | 123, 196 | 0.3872 | 121 (removed) | 109 (removed) |
| 8 | 0 | 123, 229 | 0.3864 | 121 (removed) | 147 (kept) |
| 9 | 39 | 8, 32 | 0.3845 | 145 (kept) | 118 (kept) |
| 10 | 30 | 31, 174 | 0.3815 | 171 (kept) | 79 (removed) |

Agreement with Level 1: the distribution of the pair cosines of each layer against `pairs.all` of `feasibility/level1.json`, 40 layers. The columns are the largest absolute difference over the layers and the mean over the layers of each statistic in this run and in Level 1.

| statistic | largest difference | mean here | mean in Level 1 |
|---|---|---|---|
| mean | 0.000e+00 | 0.005 | 0.005 |
| q05 | 0.000e+00 | -0.001 | -0.001 |
| q25 | 0.000e+00 | 0.001 | 0.001 |
| q50 | 0.000e+00 | 0.003 | 0.003 |
| q75 | 0.000e+00 | 0.007 | 0.007 |
| q95 | 0.000e+00 | 0.015 | 0.015 |

### Stop rule

A0.26: if neither new arm is ahead of B-zero at the same rate by 8 points or more in at least one family, the look ends: no further recipe, row rule or format is tried, and the full study of this protocol is not run. If one arm is ahead by 8 points or more in a family, that arm and B-zero are rebuilt from a second calibration draw and scored again before anything is read from it. The difference is the family score of the arm minus the family score of B-zero at the same rate, in points of the family score. A family has 100, 50, 50, 50 items, so 8 points is 8, 4, 4, 4 items of those families.

- stop rule, B-soup4-TIES, 50% removed, math: ahead of B-zero by 8 points or more: no (-97.0)
- stop rule, B-soup4-TIES, 50% removed, code: ahead of B-zero by 8 points or more: no (-80.0)
- stop rule, B-soup4-TIES, 50% removed, short_qa: ahead of B-zero by 8 points or more: no (-68.0)
- stop rule, B-soup4-TIES, 50% removed, classification: ahead of B-zero by 8 points or more: no (-84.0)
- stop rule, B-soup4-align, 50% removed, math: ahead of B-zero by 8 points or more: no (-2.0)
- stop rule, B-soup4-align, 50% removed, code: ahead of B-zero by 8 points or more: no (+0.0)
- stop rule, B-soup4-align, 50% removed, short_qa: ahead of B-zero by 8 points or more: no (-2.0)
- stop rule, B-soup4-align, 50% removed, classification: ahead of B-zero by 8 points or more: no (-2.0)
- stop rule, B-soup4-TIES, 75% removed, math: ahead of B-zero by 8 points or more: no (-89.0)
- stop rule, B-soup4-TIES, 75% removed, code: ahead of B-zero by 8 points or more: no (-60.0)
- stop rule, B-soup4-TIES, 75% removed, short_qa: ahead of B-zero by 8 points or more: no (-52.0)
- stop rule, B-soup4-TIES, 75% removed, classification: ahead of B-zero by 8 points or more: no (-62.0)
- stop rule, B-soup4-align, 75% removed, math: ahead of B-zero by 8 points or more: no (+2.0)
- stop rule, B-soup4-align, 75% removed, code: ahead of B-zero by 8 points or more: no (-6.0)
- stop rule, B-soup4-align, 75% removed, short_qa: ahead of B-zero by 8 points or more: no (+0.0)
- stop rule, B-soup4-align, 75% removed, classification: ahead of B-zero by 8 points or more: no (+4.0)

stop rule: met


## Selection share on the probe (A0.24)

Shares of the 2,048 probe tokens of the calibration run (hidden states of the Full model), mean over the 40 layers, with the lowest and highest layer in brackets. A gate is the mean over tokens of the gate a row receives (0 when it is not in the top-8). `expert_soup.feas_level2_share` computes them with no model: the router weights of the vendor folder and the statistics of the calibration run.

### Stock format: the new router rows

Each new row is built by the assembler's rule (A0.3). The members columns are the experts of the group in the Full model: the share of tokens that select at least one of them, their summed gate, and the mean number of them in the top-8.

#### S1-avg.r50

| group | members | new row: share | new row: gate | rank among kept | members in Full: share | members in Full: gate | members in Full: in top-8 |
|---|---|---|---|---|---|---|---|
| 0 | 129 | 0.00% (0.00% to 0.00%) | 0.00000 | 116.1 | 88.30% | 0.2901 | 2.707 |

#### S4-avg.r50

| group | members | new row: share | new row: gate | rank among kept | members in Full: share | members in Full: gate | members in Full: in top-8 |
|---|---|---|---|---|---|---|---|
| 0 | 81 | 0.20% (0.00% to 7.67%) | 0.00020 | 109.3 | 70.01% | 0.1744 | 1.644 |
| 1 | 33 | 0.63% (0.00% to 7.42%) | 0.00058 | 103.3 | 36.16% | 0.0791 | 0.728 |
| 2 | 13 | 1.49% (0.00% to 8.40%) | 0.00166 | 92.5 | 16.76% | 0.0327 | 0.296 |
| 3 | 5 | 1.83% (0.00% to 15.09%) | 0.00199 | 83.6 | 9.39% | 0.0144 | 0.128 |

### Redirect format: the removed experts that a soup would answer

A soup receives the gates of the removed experts of its group. Share: tokens with at least one selected member. Gate: mean summed gate of the selected members. In top-8: mean number of selected members.

#### B-soup1.r50

| group | members | share | gate | in top-8 |
|---|---|---|---|---|
| 0 | 128 | 88.06% (73.39% to 96.88%) | 0.2874 | 2.683 |
| all removed | 128 | 88.06% | 0.2874 | 2.683 |

#### B-soup4.r50

| group | members | share | gate | in top-8 |
|---|---|---|---|---|
| 0 | 79 | 68.44% (2.10% to 92.04%) | 0.1652 | 1.563 |
| 1 | 32 | 34.29% (0.88% to 84.72%) | 0.0765 | 0.704 |
| 2 | 14 | 18.02% (0.63% to 79.93%) | 0.0363 | 0.328 |
| 3 | 3 | 7.25% (0.00% to 41.11%) | 0.0094 | 0.087 |
| all removed | 128 | 88.06% | 0.2874 | 2.683 |

#### B-soup4.r75

| group | members | share | gate | in top-8 |
|---|---|---|---|---|
| 0 | 116 | 77.05% (4.64% to 99.95%) | 0.3415 | 2.993 |
| 1 | 52 | 45.91% (4.10% to 99.90%) | 0.1564 | 1.370 |
| 2 | 19 | 20.96% (1.07% to 97.66%) | 0.0546 | 0.476 |
| 3 | 5 | 9.48% (0.63% to 48.58%) | 0.0149 | 0.132 |
| all removed | 192 | 99.77% | 0.5674 | 4.971 |

## Memory (A0.24)

The generator now sets an MLX cache limit (2 GiB by default) and clears the cache after every item. The check: Full on 5 design items per family, before and after the change, same outputs (identical, `soup_eval same`).

| run | wall seconds | peak footprint GiB | max resident GiB |
|---|---|---|---|
| 20 items before the change | 71.7 | 23.7 | 6.4 |
| 20 items after the change | 67.5 | 19.5 | 7.1 |

Peak footprint of the full runs before the change (8 runs): 35.3 to 36.4 GiB. After the change (9 runs): 7.2 to 22.5 GiB.

## Runs

Wall time and peak memory are those of `/usr/bin/time -l` for the whole command (model load included). Generation time is the time between the start and the end of the run in its meta file; tokens per second is generated tokens over generation time (prompt processing and scoring included).

| step | wall seconds | generated tokens | generation seconds | tokens per second | peak footprint GiB | max resident GiB |
|---|---|---|---|---|---|---|
| assemble.P-REAP.r75 | 35.1 |  |  |  | 6.6 | 3.8 |
| assemble.P-REAP | 61.7 |  |  |  | 7.0 | 6.7 |
| assemble.S1-avg | 84.6 |  |  |  | 9.6 | 8.0 |
| assemble.S1-rep | 84.1 |  |  |  | 8.1 | 6.6 |
| check_pairs | 310.5 |  |  |  | 4.6 | 5.4 |
| i7.P-REAP.r75 | 11.7 |  |  |  | 1.0 | 0.9 |
| i7.P-REAP | 17.9 |  |  |  | 1.1 | 1.0 |
| i7.S1-avg | 19.2 |  |  |  | 1.1 | 1.0 |
| i7.S1-rep | 18.4 |  |  |  | 1.1 | 1.0 |
| limit512.run.Full.repeat1 | 813.9 | 46839 | 800.0 | 58.5 | 36.3 | 16.5 |
| limit512.run.Full | 734.4 | 46839 | 722.0 | 64.9 | 36.2 | 14.2 |
| memtest.after | 67.5 |  |  |  | 19.5 | 7.1 |
| memtest.before | 71.7 |  |  |  | 23.7 | 6.4 |
| pairs | 475.5 |  |  |  | 4.5 | 5.6 |
| plan.B-const | 2.7 |  |  |  | 0.4 | 0.4 |
| plan.B-soup1 | 2.7 |  |  |  | 0.4 | 0.4 |
| plan.B-soup4-TIES.r75 | 216.8 |  |  |  | 3.6 | 5.4 |
| plan.B-soup4-TIES | 209.2 |  |  |  | 3.6 | 5.2 |
| plan.B-soup4-align.r75 | 334.9 |  |  |  | 3.8 | 5.0 |
| plan.B-soup4-align | 264.1 |  |  |  | 4.0 | 5.4 |
| plan.B-soup4.r75 | 187.6 |  |  |  | 3.8 | 5.3 |
| plan.B-soup4 | 191.4 |  |  |  | 3.7 | 5.3 |
| plan.B-zero.r75 | 2.7 |  |  |  | 0.4 | 0.4 |
| plan.B-zero | 2.7 |  |  |  | 0.4 | 0.4 |
| plan.P-REAP.r75 | 2.6 |  |  |  | 0.4 | 0.4 |
| plan.P-REAP | 3.6 |  |  |  | 0.4 | 0.4 |
| plan.S1-avg | 2.8 |  |  |  | 0.4 | 0.4 |
| plan.S1-rep | 2.7 |  |  |  | 0.4 | 0.4 |
| plan.S4-avg | 212.9 |  |  |  | 3.8 | 5.3 |
| redirect.B-const | 4.7 |  |  |  | 0.4 | 0.5 |
| redirect.B-soup1 | 28.4 |  |  |  | 2.8 | 3.5 |
| redirect.B-soup4-TIES.r75 | 25501.8 (not valid: the laptop slept during this build, the wall time includes about 6 hours of sleep (user time 2162 seconds)) |  |  |  | 22.9 | 23.8 |
| redirect.B-soup4-TIES | 1422.0 |  |  |  | 16.6 | 12.5 |
| redirect.B-soup4-align.r75 | 243.5 |  |  |  | 10.9 | 9.9 |
| redirect.B-soup4-align | 168.2 |  |  |  | 8.0 | 7.4 |
| redirect.B-soup4.r75 | 45.2 |  |  |  | 16.1 | 10.7 |
| redirect.B-soup4 | 29.3 |  |  |  | 9.3 | 8.3 |
| redirect.B-zero.r75 | 3.0 |  |  |  | 0.3 | 0.4 |
| redirect.B-zero | 4.3 |  |  |  | 0.3 | 0.4 |
| run.B-const | 1007.9 | 58839 | 998.0 | 59.0 | 36.4 | 16.0 |
| run.B-soup1 | 1029.4 | 53729 | 1020.0 | 52.7 | 20.1 | 5.4 |
| run.B-soup4-TIES.r75 | 421.4 | 24052 | 412.0 | 58.4 | 22.5 | 13.5 |
| run.B-soup4-TIES | 397.9 | 17640 | 387.0 | 45.6 | 22.5 | 16.7 |
| run.B-soup4-align.r75 | 1192.1 | 64387 | 1183.0 | 54.4 | 22.5 | 14.0 |
| run.B-soup4-align | 1274.0 | 53057 | 1262.0 | 42.0 | 22.5 | 13.8 |
| run.B-soup4.r75 | 1098.3 | 61383 | 1088.0 | 56.4 | 22.5 | 14.9 |
| run.B-soup4 | 962.1 | 53259 | 953.0 | 55.9 | 22.4 | 15.0 |
| run.B-zero.r75 | 829.3 | 60531 | 822.0 | 73.6 | 19.9 | 11.0 |
| run.B-zero | 948.9 | 56662 | 938.0 | 60.4 | 36.3 | 16.1 |
| run.Full | 870.3 | 54909 | 858.0 | 64.0 | 36.3 | 12.7 |
| run.P-REAP.r75 | 965.8 | 69509 | 961.0 | 72.3 | 7.2 | 6.4 |
| run.P-REAP | 815.8 | 55128 | 808.0 | 68.2 | 35.4 | 10.6 |
| run.S1-avg | 878.6 | 56360 | 871.0 | 64.7 | 35.4 | 10.6 |
| run.S1-rep | 865.5 | 56360 | 857.0 | 65.8 | 35.3 | 10.6 |

Total wall time of the steps listed: 19951 seconds (5.54 hours). It leaves out 1 step whose wall time includes sleep (redirect.B-soup4-TIES.r75).

## Provenance

Token limits file SHA-256 cdbc415b1952e040ea8b656e97389b918a85cc45bcbe2a5053214c48d087c0cb. Commit and dirty flag recorded by the runs: 227fc60d79528293d2f0c1dcb212933772bddac4 (dirty); 3a3732a45e493cebd6630fd3b9351663d24024fe (dirty); 51a664c8f3405785a485e3c329f1c217522146a7 (dirty); 80a11eb4c71377a7719aea4b6b15ed2e5616d608 (dirty); afa8d573a9f586ac850526ae3a3c593ba259e818 (dirty).
