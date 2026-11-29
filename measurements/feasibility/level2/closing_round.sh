#!/bin/zsh
# Step 2 of A0.26, one arm at one rate: the commands behind the logs of feasibility/level2/logs/ (the earlier rounds
# kept the logs and not the commands).
#
#   VENDOR_DIR=<full-precision vendor folder> HF_HOME=<folder with a copy of the four design datasets> \
#     feasibility/level2/closing_round.sh <B-soup4-TIES|B-soup4-align> <50|75> <build|check|run>
#
# build: plan, redirect spec.   check: the check of the spec against the slow references on one layer (check_spec.py).
# run: the 250 design items of Math, Code, Short QA and Classification (no summary: no jury) at the limits of A0.22,
# scored by the harness.
# Names follow the logs of the earlier rounds: `<step>.<arm>.out|time`, with `.r75` before the extension at 75%.
# One model job at a time: this script runs one command and waits for it. No network: the datasets are read offline.
#
# Step 1 of A0.26 (once, no model), from the repository root:
#   /usr/bin/time -l .venv/bin/python -m expert_soup.feas_pairs --vendor "$VENDOR_DIR" \
#     --calibration feasibility/calibration --draw 1 --level1 feasibility/level1.json \
#     --out-json feasibility/level2/pairs.json --out-txt feasibility/level2/pairs.txt \
#     > feasibility/level2/logs/pairs.out 2> feasibility/level2/logs/pairs.time
# Its check, which does not import the tool: .venv/bin/python feasibility/level2/check_pairs.py "$VENDOR_DIR" \
#     feasibility/calibration feasibility/level2/pairs.json feasibility/level1.json
set -eu

arm=$1 rate=$2 step=$3
: "${VENDOR_DIR:?VENDOR_DIR must name the full-precision vendor folder}"
repo=${0:A:h:h:h}
cd "$repo"
L=feasibility/level2
suffix=""; [[ $rate == 75 ]] && suffix=".r75"
plan=$L/plans/$arm.r$rate.D1.plan.json
spec_dir=$L/redirect/$arm$suffix
log=$L/logs

timed() {  # timed <log name> <command...>: stdout to <name>.out, stderr and the `time -l` report to <name>.time
  local name=$1; shift
  /usr/bin/time -l "$@" > "$log/$name.out" 2> "$log/$name.time"
}

export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
py=.venv/bin/python
case $step in
  build)
    timed "plan.$arm$suffix" $py -m expert_soup.make_plan --vendor "$VENDOR_DIR" --calibration feasibility/calibration \
      --arm "$arm" --rate "$rate" --draw 1 --out "$plan"
    timed "redirect.$arm$suffix" $py -m expert_soup.redirect_writer --vendor "$VENDOR_DIR" --plan "$plan" \
      --calibration feasibility/calibration --out "$spec_dir" --max-tensor-gib 1.0
    ;;
  check)
    $py $L/check_spec.py "$VENDOR_DIR" feasibility/calibration "$plan" "$spec_dir/redirect.json" 20 \
      > "$log/spec_check.$arm$suffix.out"
    ;;
  run)
    timed "run.$arm$suffix" $py -m soup_eval run --role design --arm "$arm" --rate "$rate" --draw 1 \
      --model models/full-4bit --plan "$plan" --redirect "$spec_dir/redirect.json" --limits $L/limits.2048.json \
      --families math code short_qa classification
    ;;
  *) echo "step must be build, check or run" >&2; exit 2 ;;
esac
