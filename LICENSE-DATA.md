# License for the report, the data and the figures

© 2026 Julien Simon · CC BY 4.0 · [creativecommons.org/licenses/by/4.0](https://creativecommons.org/licenses/by/4.0/)

The report (`moe-expert-merge.pdf`), the text (`README.md`, `measurements/README.md`, `CHECKS.md`, `PROTOCOL.md`), the
data (`measurements/`, `results/`) and the figures (`figures/`) are licensed under the Creative Commons Attribution 4.0
International license. You may share and adapt them for any purpose, commercial included, if you credit the author and
link to this license.

Suggested credit: "Julien Simon, Solfird AI Technical Report 2026-05, CC BY 4.0."

What this license does not cover:

- The code (`code/`, `analysis/`) is under the Apache License 2.0 in `LICENSE`.
- The Solfird AI name and logo in `assets/`.
- The benchmark datasets. This repository holds no problem, passage, question, article or reference text. The item files
  hold item numbers and hashes, and the per-item records hold item numbers, the model's own output and scores. The
  prompts that `measurements/feasibility/models/*/tier3/prompts.txt` shows have the item text replaced by a marker. A
  model's output can restate or quote parts of its prompt (a problem restated before it is solved, a test line of a
  coding task); it stays as the model wrote it. Credit and license of each dataset, as the Hub lists them:

  | Dataset | Used for | License on the Hub |
  |---|---|---|
  | `openai/gsm8k` (GSM8K) | math items (test split, main configuration), calibration prompts (train split) | MIT |
  | `google-research-datasets/mbpp` (MBPP) | code items | CC BY 4.0 |
  | `rajpurkar/squad` (SQuAD) | short-answer items (validation split) | CC BY-SA 4.0 |
  | `fancyzhx/ag_news` (AG News) | classification items (test split) | license unknown on the Hub |
  | `theblackcat102/evol-codealpaca-v1` | calibration prompts, code | Apache-2.0 |
  | `databricks/databricks-dolly-15k` | calibration prompts, general instructions | CC BY-SA 3.0 |

- The outputs of the models under test (Qwen3.5-35B-A3B, Gemma 4 26B A4B and Nemotron 3.5 Lightning 30B A3B; the Gemma 4
  and Nemotron runs use 4-bit conversions from `mlx-community`, the Qwen run a 4-bit conversion made by the study). They
  come from models under their own licenses and terms (Qwen3.5 and Gemma 4: Apache-2.0 on the Hub; Nemotron 3.5
  Lightning: OpenMDW 1.1 on the Hub). This license does not decide the rights in those outputs. This repository holds no
  model file, no merged expert and no activation.
