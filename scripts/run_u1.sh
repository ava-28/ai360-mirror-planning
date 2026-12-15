#!/bin/bash
# Full U1 (CPU, about 5 hours with 4 processes). Start from the AI360 folder:
#   nohup caffeinate -is bash scripts/run_u1.sh > results/U1/run.log 2>&1 &
# Watch:  tail -f results/U1/run.log
# Stop:   pkill -f experiments.U1.run_u1; pkill -f experiments.E2_baselines.run_e2
# Safe to restart: finished runs are skipped.
cd "$(dirname "$0")/.."
[ -f .venv/bin/activate ] && source .venv/bin/activate
echo "start $(date)"
python -m experiments.U1.run_u1 --jobs 4
echo "end $(date)"
