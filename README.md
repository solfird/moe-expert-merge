<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/solfird-ai-on-dark.svg">
  <img src="assets/solfird-ai-on-light.svg" alt="Solfird AI" width="240">
</picture>

# Ugly vegetables don’t make good soup: Merging the experts that pruning removes gave no consistent gain without training

Solfird AI Technical Report 2026-05 · November 2026 · Julien Simon

[Report (PDF, 18 pages)](moe-expert-merge.pdf) · [GitHub](https://github.com/solfird/moe-expert-merge) · DOI [10.5281/zenodo.24653655](https://doi.org/10.5281/zenodo.24653655) (all versions: [10.5281/zenodo.24653654](https://doi.org/10.5281/zenodo.24653654)) · version 1.0

## The result

Merging the experts that pruning removes did not beat deleting them, on any of three open models with many small experts,
when nothing is trained. At 50% of the experts removed, no merged expert (a soup) ends more than 4 points from the simplest
control on Qwen3.5-35B-A3B, and none more than 5 on Nemotron 3.5 Lightning 30B A3B; the control answers nothing for the
removed experts. The measurements give the reason. The experts of a layer are close to unrelated in their weights on all
three models (cosine 0.002 to 0.013), and close to unrelated in their outputs on two, so an average of them is small and
its router row attracts almost no token (0.00% and 0.03%). On Gemma 4 the row is alive (95.9%), and a merged expert behind
it scores within 6 points of an expert whose weights are all zero.

So, without training, prefer pruning to these merges on models with many small experts. Treat the share of the output
that the removed experts carried as a design choice, because dropping it, giving it to an empty slot or sharing it among
the kept experts moved scores as much as the merges did. Build each method from at least two calibration draws: one draw
moved a task score by up to 30 points.

The question: keep exactly the experts that pruning keeps, bit for bit, and change only what happens to the removed ones.
Delete them, or merge them into one or a few new experts. Does the merge keep anything the deletion loses? Three models in
4-bit on one laptop (Qwen3.5-35B-A3B, Gemma 4 26B A4B, Nemotron 3.5 Lightning 30B A3B), 250 design items in four task
families (100 math, 50 code, 50 short answers, 50 classification), 50% and 75% of the experts removed, no training.

![Three panels, one column of evidence per model. Left: share of expert pairs whose outputs point the same way, 0.05% on Qwen, 0.00% on Nemotron and 27% on Gemma 4. Middle: share of probe tokens that pick the averaged router row, 0.00% on Qwen, 0.03% on Nemotron and 96% on Gemma 4, against 88% to 98% for the experts it replaces. Right: points a merged soup scores above its control on each task at half the experts removed, between minus 2 and plus 6, all inside the 8-point band that the protocol does not read.](figures/teaser.png)

*Left: the share of expert pairs whose outputs have a cosine of 0.2 or more; the diamond is the same share once the output that all experts share is removed. Middle: the share of probe tokens whose router picks the merged expert's row (color) or one of the experts that went into the merge (grey). Right: points a merged soup scores above its control on one task, half the experts removed; the grey band is the 8 points that the protocol fixed in advance.*

## Main results

| Result | Value | Basis |
|---|---|---|
| Weights of two experts alike | Cosine 0.002 on Qwen, 0.002 on Gemma, 0.013 on Nemotron | Measured, all pairs of all MoE layers |
| Outputs of two experts alike (cosine 0.2 or more) | 0.05% of pairs on Qwen, 0.00% on Nemotron, 27% on Gemma (0.17% once the shared component is removed) | Measured, all pairs |
| Tokens that pick an averaged router row | 0.00% on Qwen, 0.03% on Nemotron, 95.9% on Gemma | Measured, probe tokens |
| A soup that receives its members' tokens, against answering nothing, Qwen and Nemotron | At 50% removed no soup is more than 4 points away on Qwen and 5 on Nemotron, in any family | Design items, one build per arm |
| TIES-Merging on Qwen | Garbled text on every task, 0 correct at 50% removed | Design items, one build |
| Layer error against answers on Qwen, 50% removed | Answering nothing has the lower layer error (0.285 against 0.427) and the answers do not differ by 8 points | Design items, one build |
| Merged expert behind its own row, Gemma | Within 6 points of an expert of zeros in every family | Intervention |
| Where the removed experts' share of the output goes, Gemma, classification | Dropped 31 of 50, to an empty slot 39, shared over the kept experts 39 | Design items, one build |
| Four aligned soups on Gemma, two calibration draws | Against answering nothing two leads hold on both draws (short answers at 50% removed, math at 75%); against standard pruning none does | Design items, two draws |
| One build per method | A family score moved by up to 30 points between two calibration draws | Design items, two draws |

Statements are graded as measured (every pair or token), intervention, or design items (the 250 items the protocol set
aside to choose settings, not held-out items). A difference under 8 points is a rule of the protocol, not an interval. Each
arm is built once per draw, so the tables carry no interval for the variance between builds.

## Reproduce the numbers and the figures

No model, no GPU, no network after the first run, no paid API and no dataset download. You need [uv](https://docs.astral.sh/uv/)
and poppler (`pdftotext`).

```sh
sh analysis/reproduce.sh
git diff --stat results/ CHECKS.md
```

The script reads the stored records and result files in `measurements/`, writes `results/numbers.json` (1,308 numbers),
`results/tables.md`, the LaTeX table fragments in `results/tables/` and `CHECKS.md`, checks every number printed in the
PDF against them (`results/pdf_number_check.md`), and rebuilds the figures with matplotlib 3.9.2 pinned in
`analysis/requirements-figures.txt`. The `git diff` command must print nothing. The PNG figures are byte for byte the
same on a rebuild; the PDF figures can differ, because they embed font subsets and the font library is not pinned.
The check of the PDF reads 779 numbers and finds every one outside the related work, where 28 are numbers quoted from
other papers.

The tests of the code and of the scripts:

```sh
uv sync --frozen --extra mlx
uv run --frozen --extra mlx pytest
uv run --no-project --python 3.12 --with-requirements analysis/requirements-figures.txt --with pytest==9.2.0 \
  python -m pytest analysis/tests/test_make_figures.py analysis/tests/test_make_explainers.py
```

The measurements themselves (building the models, generating the answers) need the three models and a laptop with 48 GB;
see "What you cannot reproduce".

## What is in this repository

| Path | Content |
|---|---|
| [`moe-expert-merge.pdf`](moe-expert-merge.pdf) | The report |
| [`measurements/`](measurements) | Every stored answer, score and result file the numbers are read from, and the logs of the commands; [`measurements/README.md`](measurements/README.md) says where to start |
| [`PROTOCOL.md`](PROTOCOL.md) | The protocol and its dated amendments A0.1 to A0.39, each written before the runs it governs |
| [`analysis/`](analysis) | The scripts that compute the report's numbers, tables, checks and figures, and their tests |
| [`results/`](results) | Their outputs: `numbers.json`, `tables.md`, `tables/`, `pdf_number_check.md` |
| [`CHECKS.md`](CHECKS.md) | The tables of the checks: parity of every arm, the kept experts, the merge recipes, the independent recheck, the numbers behind statements of the text, the layer error, the draw-to-draw shift and the Qwen 4-bit control |
| [`code/`](code) | The study code and its tests: `expert_soup/` (pruning, folding and soup merging, the arms, the feasibility tools), `soup_eval/` (the evaluation harness, the scoring and the sandbox for code answers), `soup_analysis/`, `tools/` (the item draw and the leakage audit) |
| [`figures/`](figures) | The figures of the report, as PDF and PNG |
| [`LICENSE-DATA.md`](LICENSE-DATA.md) | Licenses of the data, the datasets and the model outputs |

The PDF names the scripts `paper/paper_numbers.py`, `paper/check_numbers.py`, `paper/tables_gen.py`,
`paper/make_figures.py` and `paper/check_tex_numbers.py`, and the checks file `paper/CHECKS.md`. In this repository the
scripts are in `analysis/` and the checks file is `CHECKS.md`. `check_numbers.py` and `check_tex_numbers.py` compare the
text with the working draft and the LaTeX sources, which are not published; `check_pdf_numbers.py` does that comparison
against the PDF.

## Where each result comes from

Section numbers are those of the report.

| Result | Section | Evidence |
|---|---|---|
| Design items, setup, protocol | 2, Appendix B | [`items/`](measurements/items), [`PROTOCOL.md`](PROTOCOL.md), [`level2.json`](measurements/feasibility/level2.json) |
| Experts alike in weights and outputs | 3 | [`summary.json`](measurements/feasibility/models/summary.json), [`pairs.json`](measurements/feasibility/level2/pairs.json), the `shared.json` of [`gemma4`](measurements/feasibility/models/gemma4/shared.json), [`nemotron`](measurements/feasibility/models/nemotron/shared.json), [`qwen-full`](measurements/feasibility/models/qwen-full/shared.json) and [`qwen-4bit`](measurements/feasibility/models/qwen-4bit/shared.json), [`figures/pairs.png`](figures/pairs.png) |
| Averaged router row attracts tokens | 4 | [`selection_share.json`](measurements/feasibility/level2/selection_share.json), [`summary.json`](measurements/feasibility/models/summary.json) |
| Soups on Qwen | 5 | [`runs/design/`](measurements/runs/design), [`level2.json`](measurements/feasibility/level2.json), [`qwen-rescore.json`](measurements/feasibility/models/qwen-rescore.json) |
| Layer error against answers | 5 | [`level1.json`](measurements/feasibility/level1.json), [`level2.json`](measurements/feasibility/level2.json) |
| Soups on Nemotron | 5 | [`runs/nemotron/design/`](measurements/runs/nemotron/design), [`tier3.json`](measurements/feasibility/models/nemotron/tier3.json), [`tier3.rescore.json`](measurements/feasibility/models/nemotron/tier3.rescore.json) |
| Gemma 4, both calibration draws | 6 | [`runs/gemma4/design/`](measurements/runs/gemma4/design), [`tier3.json`](measurements/feasibility/models/gemma4/tier3.json), [`tier3.rescore.json`](measurements/feasibility/models/gemma4/tier3.rescore.json), [`figures/gemma.png`](figures/gemma.png) |
| Every number of the tables | 1 to 6 | [`numbers.json`](results/numbers.json), [`tables.md`](results/tables.md), [`paper_numbers.py`](analysis/paper_numbers.py), [`tables_gen.py`](analysis/tables_gen.py) |
| Parity, kept experts, merge recipes, recheck, Qwen 4-bit control | Appendix A | [`CHECKS.md`](CHECKS.md), [`parity.json`](measurements/checks/parity.json), the parity files of each arm in [`feasibility/models/`](measurements/feasibility/models) |
| Independent recheck from the raw weights | Appendix A | [`check_summary.py`](measurements/feasibility/level2/check_summary.py), [`check_pairs.py`](measurements/feasibility/level2/check_pairs.py), [`check_models.py`](measurements/feasibility/models/check_models.py) and their outputs in the same folders |

## What you cannot reproduce from this repository

- **Building the models and generating the answers.** They need Qwen3.5-35B-A3B (converted to 4 bits by `code/expert_soup`),
  `mlx-community/gemma-4-26b-a4b-it-4bit` and `mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit` at the revisions
  in Appendix B of the report, MLX 0.32.4, a Docker sandbox for the code answers, and an Apple M3 Max with 48 GB. The
  command logs are in `measurements/feasibility/level2/logs/` and `measurements/feasibility/models/*/tier3/logs/`; the
  `run_*.sh` scripts next to them list the commands.
- **The activations.** The calibration passes wrote probes, layer statistics and router statistics of 0.6 to 1 GB per model
  and draw (`.safetensors`, `.h5`). They are not published. `measurements/feasibility/*/calibration/meta.D*.json` holds their
  hashes, sizes and settings, and `code/expert_soup/calibrate.py` rebuilds the calibration.
- **The dataset text.** The items are published as item numbers and hashes. `code/soup_eval/items.py` downloads the text
  from the Hugging Face Hub at the revisions in `measurements/items/` and refuses a text whose hash differs. The leakage audits
  of the item draw quote the overlapping text, so they are not published; `code/tools/leakage_audit.py` rebuilds them.
- **The model and data lists of Appendix B.** `analysis/tables_gen.py --hub ~/.cache/huggingface/hub` writes them from a
  local Hugging Face cache with the pinned revisions.
- **The two outside reviews of the draft.** They are not part of the evidence of the report.

## Limits

No training follows any merge. All models run in 4-bit. The calibration text comes from the task sources. The results use
design items, one build per arm, and two builds for standard pruning, answering nothing and the aligned soups on Gemma.
Answers stop at a token limit, so at 75% removed many code scores mix quality and loops. Memory was not compared at equal
size with quantization or a smaller model. Section 8 of the report gives the limits in full.

## Corrections

Found an error? [Open an issue](https://github.com/solfird/moe-expert-merge/issues). A correction is a new release of this
repository, and its release notes say what changed.

## Cite

```bibtex
@techreport{simon2026soup,
  author      = {Simon, Julien},
  title       = {{Ugly vegetables don't make good soup: Merging the experts that pruning removes gave no consistent gain without training}},
  institution = {Solfird AI},
  number      = {2026-05},
  year        = {2026},
  month       = nov,
  doi         = {10.5281/zenodo.24653655},
  url         = {https://github.com/solfird/moe-expert-merge},
}
```

GitHub's "Cite this repository" button gives the same reference from [`CITATION.cff`](CITATION.cff).

## Licenses

- The report, the figures and the data: CC BY 4.0, with the exceptions listed in [`LICENSE-DATA.md`](LICENSE-DATA.md).
- The code: Apache 2.0, in [`LICENSE`](LICENSE).
- The Solfird AI name and logo in `assets/` are not under these licenses.

This work had no funding from any model vendor. Contact: julien@solfird.ai.
