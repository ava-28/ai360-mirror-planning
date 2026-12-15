#!/bin/bash
# Stop the overnight runs (detector training and planning) and the caffeinate keeping the Mac awake.
#   bash scripts/stop_overnight.sh
pkill -f overnight_e1.sh
pkill -f overnight_planning.sh
pkill -f "perception.training.train"
pkill -f "perception.inference.predict"
pkill -f "experiments.E1_detector"
pkill -f "experiments.E2_baselines.run_e2"
pkill -f "caffeinate -is bash scripts/overnight_"
sleep 1
if pgrep -f "overnight_|perception\.|run_e2|caffeinate -is" > /dev/null; then
    echo "something is still running:"
    pgrep -fl "overnight_|perception\.|run_e2|caffeinate -is"
else
    echo "stopped. Finished runs are kept; running the start command again resumes where it left off."
fi
