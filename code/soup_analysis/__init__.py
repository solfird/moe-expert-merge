"""Analysis of the moe-expert-soup study: loading, measures, inference, selection and gate (PROTOCOL A0.6, A0.7).

Record schema (a contract with `soup_eval`, never changed here):
`runs/<role>/<arm>/r<rate>/D<draw>/records.<family>.jsonl`, `meta.json`, and `runs/<role>/jury/verdicts.jsonl`.
The package uses numpy only; the simulation also uses scipy (`scipy.special.ndtri`).
"""
