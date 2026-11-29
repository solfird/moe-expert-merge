#!/bin/zsh
# A0.36, second calibration draw, only if a reuse arm (B-soup1 or B-soup4-align) was ahead of B-zero by 8 points or more
# in a family: the commands that rebuild that arm and B-zero from 96 other prompts of the sources of D1 and score them
# again.
#
#   NEMOTRON_DIR=<snapshot of mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit> \
#   HF_HOME=<folder with a copy of the four design datasets> \
#     feasibility/models/nemotron/tier3/run_tier3_draw2.sh <calibrate|build|parity|run> [<arm> <rate>]
#
# calibrate: the calibration pass named draw 2: the next 32 prompts of each source of D1 (the 33rd to the 64th, the
#            rule of A0.20 with the next unused prompts), same settings as draw 1 (256 new tokens, probe of 2,048).
#            Into feasibility/models/nemotron/draw2/calibration/.
# build, parity: as run_tier3.sh, into feasibility/models/nemotron/tier3.D2/ (plans named D2).
# run:       the harness, `--draw 2`, into runs/nemotron/design/<arm>/r<rate>/D2.
# One model job at a time. Logs: tier3.D2/logs/<step>.<arm>.r<rate>.out|time (calibrate.out|time).
set -eu

step=$1 arm=${2:-} rate=${3:-}
: "${NEMOTRON_DIR:?NEMOTRON_DIR must name the snapshot of Nemotron 3.5 Lightning}"
repo=${0:A:h:h:h:h:h}
cd "$repo"
T=feasibility/models/nemotron/tier3.D2
D2=feasibility/models/nemotron/draw2
CAL=$D2/calibration
LIMITS=feasibility/level2/limits.2048.json
REVISION=${NEMOTRON_DIR:t}
mkdir -p $T/logs

timed() {  # timed <log name> <command...>
  local name=$1; shift
  /usr/bin/time -l "$@" > "$T/logs/$name.out" 2> "$T/logs/$name.time"
}

export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
py=.venv/bin/python
case $step in
  calibrate)
    timed calibrate $py -m expert_soup.feas_models calibrate --model nemotron --folder "$NEMOTRON_DIR" --out $D2 \
      --draw 2 --item-draw 1 --skip 32
    ;;
  build)
    timed "build.$arm.r$rate" $py -m expert_soup.feas_nemotron_tier3 build --folder "$NEMOTRON_DIR" \
      --calibration $CAL --arm "$arm" --rate "$rate" --draw 2 --out $T
    ;;
  parity)
    timed "parity.$arm.r$rate" $py -m expert_soup.feas_nemotron_tier3 parity --folder "$NEMOTRON_DIR" \
      --calibration $CAL --arm "$arm" --rate "$rate" --draw 2 --out $T
    ;;
  run)
    timed "run.$arm.r$rate" $py -m soup_eval run --role design --arm "$arm" --rate "$rate" --draw 2 \
      --model "$NEMOTRON_DIR" --model-revision "$REVISION" --plan $T/plans/$arm.r$rate.D2.plan.json \
      --arm-spec $T/specs/$arm.r$rate.json --limits $LIMITS --runs-root runs/nemotron \
      --families math code short_qa classification
    ;;
  *) echo "step must be calibrate, build, parity or run" >&2; exit 2 ;;
esac
