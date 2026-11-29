# Precision control of A0.28: Qwen3.5-35B-A3B, dequantized 4-bit weights against the full-precision values

Exploratory (A0.28). It supports no claim of section 1 of the protocol.

The weights read here are the dequantized 4-bit weights of `models/full-4bit` (router and experts, float32). The full-precision values are those of `feasibility/level0.json` and `feasibility/level2/pairs.json`, read and not recomputed. The probe and the calibration statistics (draw D1) are the same in both.

- Layers: 40 MoE layers of 256 experts, top-8, 2,048 probe tokens per layer.
- Commit: 4d346186b29558ac7de1ba8d3c3ac089e7311afa (with uncommitted changes).
- Choices to be recorded by the author:
  - Level 0 is the raw table only: A0.28 lists four measures and no alignment
  - the router of the 4-bit conversion is 4 bits (the fixed recipe of A0.14), and the probe selections use its dequantized rows; the full-precision run used the vendor bf16 rows
  - the calibration statistics, the probe and the REAP kept set are those of the earlier run (draw D1 of the 4-bit model); only the weights change
  - the full-precision values are read from the files on file, not recomputed

## Level 0, raw weights

Mean over the layers of the per-layer median (q50) of each statistic, to three decimals.

| measure | full precision (on file) | 4-bit weights | difference |
|---|---|---|---|
| difference ratio gate_up | 0.997 | 0.997 | +0.0000 |
| difference ratio down | 0.998 | 0.998 | +0.0000 |
| difference ratio both | 0.997 | 0.997 | +0.0000 |
| sign agreement gate_up | 0.501 | 0.505 | +0.0042 |
| sign agreement down | 0.501 | 0.505 | +0.0042 |
| sign agreement both | 0.501 | 0.505 | +0.0042 |
| weight cosine both | 0.002 | 0.002 | -0.0000 |
| mean-expert ratio both | 0.076 | 0.076 | -0.0001 |

## Pair counts of A0.26 step 1, all probe tokens and co-selected tokens

| tokens | weights | pairs | max | p99 | p99.9 | at or above 0.1 | at or above 0.2 | at or above 0.5 |
|---|---|---|---|---|---|---|---|---|
| all probe tokens | full precision (on file) | 1,305,600 | 0.5212 | 0.0543 | 0.1676 | 5,547 (0.4249%) | 599 (0.0459%) | 1 (0.0001%) |
| all probe tokens | 4-bit weights | 1,305,600 | 0.5173 | 0.0532 | 0.1658 | 5,396 (0.4133%) | 560 (0.0429%) | 1 (0.0001%) |
| co-selected tokens (shares of all pairs) | full precision (on file) | 1,305,600 | 0.5185 | 0.2295 | 0.3592 | 911 (0.0698%) | 245 (0.0188%) | 2 (0.0002%) |
| co-selected tokens (shares of all pairs) | 4-bit weights | 1,305,600 | 0.5213 | 0.2299 | 0.3588 | 853 (0.0653%) | 231 (0.0177%) | 2 (0.0002%) |

Eligible co-selected pairs (at least 20 tokens with both selected): 14,919 with the full-precision weights, 14,495 with the 4-bit weights.
Pairs at or above 0.5 (similar pairs): 1 and 1 on all probe tokens; 2 and 2 on the co-selected tokens.
Largest difference, over the layers, of the count of a layer between the two weights: at or above 0.1: 146, at or above 0.2: 39, at or above 0.5: 0.

### The ten highest pairs on all probe tokens, 4-bit weights

- layer 39, pair 1: experts (62, 116), cosine 0.5173, probe tokens with both selected 24; expert 62 frequency rank 18 (2273 selections), REAP kept at 50%; expert 116 frequency rank 90 (1193 selections), REAP kept at 50%
- layer 39, pair 2: experts (13, 116), cosine 0.4185, probe tokens with both selected 41; expert 13 frequency rank 11 (2522 selections), REAP kept at 50%; expert 116 frequency rank 90 (1193 selections), REAP kept at 50%
- layer 39, pair 3: experts (62, 92), cosine 0.4104, probe tokens with both selected 1; expert 62 frequency rank 18 (2273 selections), REAP kept at 50%; expert 92 frequency rank 8 (2694 selections), REAP kept at 50%
- layer 39, pair 4: experts (13, 62), cosine 0.4074, probe tokens with both selected 98; expert 13 frequency rank 11 (2522 selections), REAP kept at 50%; expert 62 frequency rank 18 (2273 selections), REAP kept at 50%
- layer 39, pair 5: experts (116, 130), cosine 0.3955, probe tokens with both selected 11; expert 116 frequency rank 90 (1193 selections), REAP kept at 50%; expert 130 frequency rank 201 (285 selections), REAP kept at 50%
- layer 39, pair 6: experts (92, 116), cosine 0.3886, probe tokens with both selected 1; expert 92 frequency rank 8 (2694 selections), REAP kept at 50%; expert 116 frequency rank 90 (1193 selections), REAP kept at 50%
- layer 39, pair 7: experts (62, 145), cosine 0.3843, probe tokens with both selected 33; expert 62 frequency rank 18 (2273 selections), REAP kept at 50%; expert 145 frequency rank 39 (1702 selections), REAP kept at 50%
- layer 39, pair 8: experts (13, 145), cosine 0.3799, probe tokens with both selected 3; expert 13 frequency rank 11 (2522 selections), REAP kept at 50%; expert 145 frequency rank 39 (1702 selections), REAP kept at 50%
- layer 39, pair 9: experts (62, 130), cosine 0.3764, probe tokens with both selected 2; expert 62 frequency rank 18 (2273 selections), REAP kept at 50%; expert 130 frequency rank 201 (285 selections), REAP kept at 50%
- layer 39, pair 10: experts (116, 145), cosine 0.3756, probe tokens with both selected 15; expert 116 frequency rank 90 (1193 selections), REAP kept at 50%; expert 145 frequency rank 39 (1702 selections), REAP kept at 50%
