# Rescoring of the code records in the sandbox (A0.32)

9 runs, 450 code records, 448 sent to the sandbox, 0 mismatches. Nothing was corrected: a mismatch is a record whose stored score or format flags differ from what the harness's own rule gives on the same output (`soup_eval.audit` flags, `soup_eval.tasks.score_answer` score, the code run in the sandbox). The author decides what follows.

- nemotron/design/B-soup1/r50/D1: 50 code records, 49 sent to the sandbox (exec_error 15, failed 3, killed 1, passed 30), 1 not sent (empty or unparseable), correct stored 30, recomputed 30, mismatches: 0
- nemotron/design/B-soup1/r75/D1: 50 code records, 50 sent to the sandbox (exec_error 27, failed 11, killed 2, passed 10), 0 not sent (empty or unparseable), correct stored 10, recomputed 10, mismatches: 0
- nemotron/design/B-soup4-align/r50/D1: 50 code records, 50 sent to the sandbox (exec_error 10, failed 11, killed 1, passed 28), 0 not sent (empty or unparseable), correct stored 28, recomputed 28, mismatches: 0
- nemotron/design/B-soup4-align/r75/D1: 50 code records, 50 sent to the sandbox (exec_error 25, failed 13, killed 1, passed 11), 0 not sent (empty or unparseable), correct stored 11, recomputed 11, mismatches: 0
- nemotron/design/B-zero/r50/D1: 50 code records, 49 sent to the sandbox (exec_error 14, failed 5, killed 1, passed 29), 1 not sent (empty or unparseable), correct stored 29, recomputed 29, mismatches: 0
- nemotron/design/B-zero/r75/D1: 50 code records, 50 sent to the sandbox (exec_error 26, failed 11, killed 2, passed 11), 0 not sent (empty or unparseable), correct stored 11, recomputed 11, mismatches: 0
- nemotron/design/Full/r0/D0: 50 code records, 50 sent to the sandbox (exec_error 5, failed 5, passed 40), 0 not sent (empty or unparseable), correct stored 40, recomputed 40, mismatches: 0
- nemotron/design/P-REAP/r50/D1: 50 code records, 50 sent to the sandbox (exec_error 9, failed 13, killed 1, passed 27), 0 not sent (empty or unparseable), correct stored 27, recomputed 27, mismatches: 0
- nemotron/design/P-REAP/r75/D1: 50 code records, 50 sent to the sandbox (exec_error 28, failed 13, passed 9), 0 not sent (empty or unparseable), correct stored 9, recomputed 9, mismatches: 0
