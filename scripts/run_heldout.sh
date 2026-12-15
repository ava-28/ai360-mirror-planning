#!/bin/bash
# Held-out evaluation (CPU, about 3 hours with 4 processes). Start from the AI360 folder:
#   nohup caffeinate -is bash scripts/run_heldout.sh > results/heldout_run.log 2>&1 &
# Watch:  tail -f results/heldout_run.log
# Stop:   pkill -f experiments.heldout.run_heldout; pkill -f experiments.E2_baselines.run_e2
# Safe to restart: finished runs are skipped.
cd "$(dirname "$0")/.."
[ -f .venv/bin/activate ] && source .venv/bin/activate
echo "start $(date)"
python -m experiments.heldout.run_heldout --jobs 4
echo "end $(date)"
