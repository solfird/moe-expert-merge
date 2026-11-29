# Rescoring of the code records in the sandbox (A0.32)

17 runs, 850 code records, 723 sent to the sandbox, 0 mismatches. Nothing was corrected: a mismatch is a record whose stored score or format flags differ from what the harness's own rule gives on the same output (`soup_eval.audit` flags, `soup_eval.tasks.score_answer` score, the code run in the sandbox). The author decides what follows.

- design/B-const/r50/D1: 50 code records, 50 sent to the sandbox (exec_error 6, failed 4, killed 1, passed 39), 0 not sent (empty or unparseable), correct stored 39, recomputed 39, mismatches: 0
- design/B-soup1/r50/D1: 50 code records, 50 sent to the sandbox (exec_error 6, failed 4, killed 1, passed 39), 0 not sent (empty or unparseable), correct stored 39, recomputed 39, mismatches: 0
- design/B-soup4-TIES/r50/D1: 50 code records, 0 sent to the sandbox (none), 50 not sent (empty or unparseable), correct stored 0, recomputed 0, mismatches: 0
- design/B-soup4-TIES/r75/D1: 50 code records, 0 sent to the sandbox (none), 50 not sent (empty or unparseable), correct stored 0, recomputed 0, mismatches: 0
- design/B-soup4-align/r50/D1: 50 code records, 50 sent to the sandbox (exec_error 7, failed 2, killed 1, passed 40), 0 not sent (empty or unparseable), correct stored 40, recomputed 40, mismatches: 0
- design/B-soup4-align/r75/D1: 50 code records, 44 sent to the sandbox (exec_error 13, failed 3, killed 1, passed 27), 6 not sent (empty or unparseable), correct stored 27, recomputed 27, mismatches: 0
- design/B-soup4/r50/D1: 50 code records, 50 sent to the sandbox (exec_error 7, failed 2, killed 1, passed 40), 0 not sent (empty or unparseable), correct stored 40, recomputed 40, mismatches: 0
- design/B-soup4/r75/D1: 50 code records, 42 sent to the sandbox (exec_error 12, failed 3, passed 27), 8 not sent (empty or unparseable), correct stored 27, recomputed 27, mismatches: 0
- design/B-zero/r50/D1: 50 code records, 50 sent to the sandbox (exec_error 6, failed 3, killed 1, passed 40), 0 not sent (empty or unparseable), correct stored 40, recomputed 40, mismatches: 0
- design/B-zero/r75/D1: 50 code records, 45 sent to the sandbox (exec_error 11, failed 4, passed 30), 5 not sent (empty or unparseable), correct stored 30, recomputed 30, mismatches: 0
- design/Full/r0/D0: 50 code records, 50 sent to the sandbox (exec_error 3, failed 5, killed 1, passed 41), 0 not sent (empty or unparseable), correct stored 41, recomputed 41, mismatches: 0
- design/P-REAP/r50/D1: 50 code records, 50 sent to the sandbox (exec_error 8, failed 2, killed 1, passed 39), 0 not sent (empty or unparseable), correct stored 39, recomputed 39, mismatches: 0
- design/P-REAP/r75/D1: 50 code records, 42 sent to the sandbox (exec_error 4, failed 7, killed 1, passed 30), 8 not sent (empty or unparseable), correct stored 30, recomputed 30, mismatches: 0
- design/S1-avg/r50/D1: 50 code records, 50 sent to the sandbox (exec_error 8, failed 2, killed 1, passed 39), 0 not sent (empty or unparseable), correct stored 39, recomputed 39, mismatches: 0
- design/S1-rep/r50/D1: 50 code records, 50 sent to the sandbox (exec_error 8, failed 2, killed 1, passed 39), 0 not sent (empty or unparseable), correct stored 39, recomputed 39, mismatches: 0
- limit512/design/Full/r0/D0: 50 code records, 50 sent to the sandbox (exec_error 5, failed 6, killed 1, passed 38), 0 not sent (empty or unparseable), correct stored 38, recomputed 38, mismatches: 0
- limit512/design/Full/r0/D0/repeat1: 50 code records, 50 sent to the sandbox (exec_error 5, failed 6, killed 1, passed 38), 0 not sent (empty or unparseable), correct stored 38, recomputed 38, mismatches: 0
