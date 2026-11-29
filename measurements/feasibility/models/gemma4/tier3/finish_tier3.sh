#!/bin/zsh
# A0.32, after the eleven runs: the rescoring of every code record in the sandbox (Gemma 4, then every Qwen design run of
# A0.21 to A0.27), the summary, and its independent check. No model is loaded: run it when no model job is running (the
# sandbox has time limits and a busy machine could turn a slow answer into a timeout).
#
#   GEMMA_DIR=<snapshot of mlx-community/gemma-4-26b-a4b-it-4bit> HF_HOME=<folder with a copy of the four design datasets> \
#     feasibility/models/gemma4/tier3/finish_tier3.sh <rescore-gemma|rescore-qwen|summary|check>
#
# Outputs: feasibility/models/gemma4/tier3.rescore.{json,md}, feasibility/models/qwen-rescore.{json,md},
# feasibility/models/gemma4/tier3.{json,md}, feasibility/models/gemma4/tier3.check.txt (logs in tier3/logs/).
set -eu

step=$1
repo=${0:A:h:h:h:h:h}
cd "$repo"
T=feasibility/models/gemma4/tier3
log=$T/logs
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
py=.venv/bin/python
: "${GEMMA_DIR:?GEMMA_DIR must name the snapshot of Gemma 4}"

case $step in
  rescore-gemma)
    /usr/bin/time -l $py -m expert_soup.feas_models_rescore --runs-root runs/gemma4 \
      --out feasibility/models/gemma4/tier3.rescore > $log/rescore.gemma.out 2> $log/rescore.gemma.time
    ;;
  rescore-qwen)
    /usr/bin/time -l $py -m expert_soup.feas_models_rescore --runs-root runs/design --runs-root runs/limit512 \
      --out feasibility/models/qwen-rescore > $log/rescore.qwen.out 2> $log/rescore.qwen.time
    ;;
  summary)
    /usr/bin/time -l $py -m expert_soup.feas_models_tier3_report --folder "$GEMMA_DIR" --tier3 $T \
      --out feasibility/models/gemma4 > $log/summary.out 2> $log/summary.time
    ;;
  check)
    $py feasibility/models/check_tier3.py runs/gemma4 items feasibility/models/gemma4/tier3.json \
      > feasibility/models/gemma4/tier3.check.txt
    ;;
  *) echo "step must be rescore-gemma, rescore-qwen, summary or check" >&2; exit 2 ;;
esac
