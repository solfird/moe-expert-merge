# measurements/

The files the report's numbers are read from, and the logs of the commands that wrote them. Nothing here is a model
weight, an activation or a copy of a dataset. Paths inside the files that named the working machine were replaced:
`<study>` is the working folder of the study, `<hf-cache>` the Hugging Face cache and `<tmp>` a scratch folder.

## Start here

| Folder | Content |
|---|---|
| [`runs/`](runs) | One folder per arm, removal rate and calibration draw, for each model: `records.<family>.jsonl` (one record per item: item number, the model's output, the score, format flags) and `meta.json` (the arm, the item files by hash, the conversion recipe, the limits). `runs/design` is Qwen3.5-35B-A3B, `runs/gemma4/design` and `runs/nemotron/design` the other two, `runs/limit512` the token-limit repeat |
| [`feasibility/level0.json`](feasibility/level0.json), [`level1.json`](feasibility/level1.json), [`level2.json`](feasibility/level2.json) | The first look at Qwen: weights, layer error, answers, with a `.md` rendering of each |
| [`feasibility/level2/`](feasibility/level2) | Qwen: pair similarity (`pairs.json`), the share of tokens that pick each new router row (`selection_share.json`), the build plans, the redirect manifests, the check scripts (`check_*.py`) and every command log in `logs/` |
| [`feasibility/models/`](feasibility/models) | The three models side by side: `summary.json` and `summary.md`, the facts sheets, the parity files, the shared-component files, Gemma 4 and Nemotron by tier (`tier1`, `tier2`, `tier3`), the rescore files, the Qwen 4-bit control, and the logs |
| [`feasibility/baseline/`](feasibility/baseline) | The scores of answering nothing at all |
| [`feasibility/calibration/`](feasibility/calibration), `feasibility/models/*/calibration/`, `feasibility/models/gemma4/draw2/` | The metadata of each calibration draw: counts, item-file hash, probe size, ties. The activations and the model completions are not published |
| [`checks/`](checks) | The Qwen router parity check and the tokenizer and conversion checks |
| [`items/`](items) | The item files: item numbers and hashes, the dataset revision, the seed, the calibration draws D1 to D5 |

## Record fields

`records.<family>.jsonl`: `arm`, `rate` (percent removed), `draw`, `role`, `family` (math, code, short_qa,
classification), `item_id` (the index in the dataset split), `output` (the model's answer), `score` (0 or 1), `aux`
(exact match and F1 for short answers), `format` (empty, cut at the token limit, repeated, unparseable), `n_prompt`,
`n_gen`. The reference text is not stored.

## What was removed from the working files

- `runs/`, the Gemma 4 and Nemotron tier-3 records and the logs hold no dataset text. The first design prompt of each family
  in `feasibility/models/*/tier3/prompts.txt` shows the item text as a marker.
- The leakage audits of the item draw quote 30 words around each overlap, which is dataset text, so they are not here. The
  tool that wrote them is `code/tools/leakage_audit.py`.
- The activations, probes and layer statistics (`.safetensors`, `.h5`), the redirect tensors and the model files.
