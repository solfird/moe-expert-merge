#!/bin/sh
# Recompute the numbers, the tables, the checks and the figures of the report from the stored records.
# No model, no GPU, no network after the first run, no paid API, no dataset download.
set -eu
cd "$(dirname "$0")/.."
PY="uv run --no-project --python 3.12 python"
FIG="uv run --no-project --python 3.12 --with-requirements analysis/requirements-figures.txt python"
$PY analysis/paper_numbers.py
$PY analysis/tables_gen.py --latex results/tables
$PY analysis/check_pdf_numbers.py
$FIG analysis/make_figures.py
$FIG analysis/make_explainers.py
