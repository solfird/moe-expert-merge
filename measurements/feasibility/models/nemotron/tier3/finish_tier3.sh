#!/bin/zsh
# A0.36, after the nine runs: the rescoring of every code record in the sandbox, twice, by two independent scripts
# (`expert_soup.feas_models_rescore`, and `soup_eval score --rescore-code` without `--fix`, which corrects nothing), the
# summary with the stop rule. No model is loaded: run it when no model job is running (the sandbox has time limits and a
# busy machine could turn a slow answer into a timeout).
#
#   NEMOTRON_DIR=<snapshot of mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit> \
#   HF_HOME=<folder with a copy of the four design datasets> \
#     feasibility/models/nemotron/tier3/finish_tier3.sh <rescore|rescore-audit|summary>
#
# Outputs: feasibility/models/nemotron/tier3.rescore.{json,md}, feasibility/models/nemotron/tier3/logs/rescore.audit.out,
# feasibility/models/nemotron/tier3.{json,md} (logs in tier3/logs/). Mismatches are reported, never corrected here.
set -eu

step=$1
repo=${0:A:h:h:h:h:h}
cd "$repo"
T=feasibility/models/nemotron/tier3
log=$T/logs
mkdir -p $log
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
py=.venv/bin/python
: "${NEMOTRON_DIR:?NEMOTRON_DIR must name the snapshot of Nemotron 3.5 Lightning}"

case $step in
  rescore)
    /usr/bin/time -l $py -m expert_soup.feas_nemotron_tier3 rescore --runs-root runs/nemotron \
      --out feasibility/models/nemotron/tier3.rescore > $log/rescore.nemotron.out 2> $log/rescore.nemotron.time
    ;;
  rescore-audit)
    /usr/bin/time -l $py -m soup_eval score --role design --runs-root runs/nemotron \
      --limits feasibility/level2/limits.2048.json --rescore-code \
      > $log/rescore.audit.out 2> $log/rescore.audit.time
    ;;
  summary)
    /usr/bin/time -l $py -m expert_soup.feas_nemotron_tier3 summary --folder "$NEMOTRON_DIR" --tier3 $T \
      --runs-root runs/nemotron --rescore feasibility/models/nemotron/tier3.rescore.json \
      --out feasibility/models/nemotron > $log/summary.out 2> $log/summary.time
    ;;
  *) echo "step must be rescore, rescore-audit or summary" >&2; exit 2 ;;
esac
