#!/bin/bash
# Overnight planning experiments (CPU). Waits until seed 0 of the detector has been
# evaluated (results/E1/e1_metrics.json), then runs, most important first:
#   E2  main comparison, all methods, 200 test scenes            -> results/E2_main
#   E4  temperature sweep for M2 (T = scale * T_fitted)          -> results/E4_temperature/
#   E3  guidance-scale sweep for M2 and B3                       -> results/E3_guidance/
#   E5  sampler step-count sweep for M2                          -> results/E5_sampling/
# and finally writes results/planning_summary.md.
#
# Start (from the AI360 folder):
#   nohup caffeinate -is bash scripts/overnight_planning.sh > results/planning_overnight.log 2>&1 &
# Watch:  tail -f results/planning_overnight.log
# Stop:   bash scripts/stop_overnight.sh
# Safe to restart: finished runs (with a summary.json) are skipped.

cd "$(dirname "$0")/.."
DATA=${DATA:-data}
N_MAIN=${N_MAIN:-200}
N_SWEEP=${N_SWEEP:-100}
STEPS=${STEPS:-200}
DETECTOR=${DETECTOR:-outputs/seed0}
ZERO_SHOT=${ZERO_SHOT:-outputs/zero_shot}
E1=${E1:-results/E1/e1_metrics.json}
echo $$ > results/planning_overnight.pid

[ -f .venv/bin/activate ] && source .venv/bin/activate
step() { echo; echo "===== $(date '+%H:%M:%S')  $*"; }

step "waiting for seed 0 to be evaluated ($E1)"
until [ -f "$E1" ] && grep -q "\"$(basename "$DETECTOR")\"" "$E1"; do sleep 60; done

run() {   # run <out folder> <extra args...>
    out=$1; shift
    if [ -f "$out/summary.json" ]; then echo "skip $out (done)"; return; fi
    step "$out"
    python -m experiments.E2_baselines.run_e2 --data "$DATA" --detector "$DETECTOR" --zero-shot "$ZERO_SHOT" \
        --e1-metrics "$E1" --steps "$STEPS" --out "$out" "$@" || echo "FAILED: $out"
}

run results/E2_main --methods B1 B0 B2 B3 M1 M2 M2zs --n-scenes "$N_MAIN"

for scale in 0.25 0.5 2 4; do
    run results/E4_temperature/scale_$scale --methods M2 --n-scenes "$N_SWEEP" --temp-scale "$scale"
done

for lam in 0.1 0.3 3 10; do
    run results/E3_guidance/lambda_$lam --methods M2 B3 --n-scenes "$N_SWEEP" --lam "$lam"
done

for steps in 20 50 100 500; do
    run results/E5_sampling/steps_$steps --methods M2 B2 --n-scenes "$N_SWEEP" --steps "$steps"
done

step "summary"
python -m experiments.collect_planning
step "all done. See results/planning_summary.md"
rm -f results/planning_overnight.pid
