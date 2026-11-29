#!/bin/zsh
# A0.36, Tier 3 on Nemotron 3.5 Lightning: the commands behind the logs of feasibility/models/nemotron/tier3/logs/.
#
#   NEMOTRON_DIR=<snapshot of mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit> \
#   HF_HOME=<folder with a copy of the four design datasets> \
#     feasibility/models/nemotron/tier3/run_tier3.sh <prompts|build|parity|run> <arm> <rate>
#
# prompts: the first design prompt of each family as the model receives it, and the stop ids 2 and 11 (no model weights
#          are read).
# build:   the plan and the spec file of the arm (plans/, specs/).
# parity:  invariant I6 of the arm on layers 1, 27 and 51; the harness refuses to run an arm whose parity has not passed.
# run:     the 250 design items of Math, Code, Short QA and Classification (no summary: no jury) at the limits of
#          feasibility/level2/limits.2048.json, by the harness, into runs/nemotron/design/<arm>/r<rate>/D1 (Full: r0/D0).
# `arm` is Full, P-REAP, B-zero, B-soup1 or B-soup4-align; `rate` is 50 or 75 (Full: 0).
# One model job at a time: this script runs one command and waits for it. No network: the datasets are read offline.
# Logs are named `<step>.<arm>.r<rate>.out|time` (`prompts.out|time` for the prompts).
set -eu

step=$1 arm=${2:-} rate=${3:-}
: "${NEMOTRON_DIR:?NEMOTRON_DIR must name the snapshot of Nemotron 3.5 Lightning}"
repo=${0:A:h:h:h:h:h}
cd "$repo"
T=feasibility/models/nemotron/tier3
log=$T/logs
CAL=feasibility/models/nemotron/calibration
LIMITS=feasibility/level2/limits.2048.json
REVISION=${NEMOTRON_DIR:t}
mkdir -p $log

timed() {  # timed <log name> <command...>: stdout to <name>.out, stderr and the `time -l` report to <name>.time
  local name=$1; shift
  /usr/bin/time -l "$@" > "$log/$name.out" 2> "$log/$name.time"
}

export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
py=.venv/bin/python
case $step in
  prompts)
    timed prompts $py -m expert_soup.feas_nemotron_tier3 prompts --folder "$NEMOTRON_DIR" --out $T/prompts.txt
    ;;
  build)
    timed "build.$arm.r$rate" $py -m expert_soup.feas_nemotron_tier3 build --folder "$NEMOTRON_DIR" \
      --calibration $CAL --arm "$arm" --rate "$rate" --out $T
    ;;
  parity)
    timed "parity.$arm.r$rate" $py -m expert_soup.feas_nemotron_tier3 parity --folder "$NEMOTRON_DIR" \
      --calibration $CAL --arm "$arm" --rate "$rate" --out $T
    ;;
  run)
    if [[ $arm == Full ]]; then
      timed "run.Full.r0" $py -m soup_eval run --role design --arm Full --rate 0 --draw 0 --model "$NEMOTRON_DIR" \
        --model-revision "$REVISION" --limits $LIMITS --runs-root runs/nemotron \
        --families math code short_qa classification
    else
      timed "run.$arm.r$rate" $py -m soup_eval run --role design --arm "$arm" --rate "$rate" --draw 1 \
        --model "$NEMOTRON_DIR" --model-revision "$REVISION" --plan $T/plans/$arm.r$rate.D1.plan.json \
        --arm-spec $T/specs/$arm.r$rate.json --limits $LIMITS --runs-root runs/nemotron \
        --families math code short_qa classification
    fi
    ;;
  *) echo "step must be prompts, build, parity or run" >&2; exit 2 ;;
esac
