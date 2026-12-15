#!/bin/bash
# Overnight E1 run on the Mac: zero-shot, then fine-tune seeds 0, 1, 2 one after another.
# After every seed the E1 tables and figures are rebuilt, so if the night runs out
# you still have results for the seeds that finished.
#
# Start (from the AI360 folder), Mac stays awake only while this runs:
#   nohup caffeinate -is bash scripts/overnight_e1.sh > results/E1/overnight.log 2>&1 &
# Watch:   tail -f results/E1/overnight.log
# Stop:    bash scripts/stop_overnight.sh
#
# Safe to restart: finished steps are skipped.

cd "$(dirname "$0")/.."
DATA=${DATA:-data}
EPOCHS=${EPOCHS:-20}
SEEDS=${SEEDS:-"0 1 2"}
OUT=${OUT:-results/E1}
mkdir -p "$OUT" outputs checkpoints
echo $$ > "$OUT/overnight.pid"

step() { echo; echo "===== $(date '+%H:%M:%S')  $*"; }

if [ -f .venv/bin/activate ]; then
    source .venv/bin/activate
fi
export PYTORCH_ENABLE_MPS_FALLBACK=1

step "checking python packages"
python -c "import torch, transformers" 2>/dev/null || pip install torch transformers
python -c "import torch; print('torch', torch.__version__, '| mps available:', torch.backends.mps.is_available())"

evaluate() {
    runs="outputs/zero_shot"
    ckpts=""
    for s in $SEEDS; do
        [ -f "outputs/seed$s/test_heldout_logits.npy" ] && runs="$runs outputs/seed$s"
        [ -f "checkpoints/segformer_seed$s/history.csv" ] && ckpts="$ckpts checkpoints/segformer_seed$s"
    done
    step "E1 evaluation on: $runs"
    python -m experiments.E1_detector.evaluate --data "$DATA" --runs $runs --out "$OUT"
    if [ -n "$ckpts" ]; then
        python -m experiments.E1_detector.plot_training --runs $ckpts --out "$OUT/figures/training_curves.png"
    fi
    python -m experiments.E1_detector.qualitative --data "$DATA" --runs $runs --out "$OUT/figures/qualitative_test.png"
    python -m experiments.E1_detector.make_report --out "$OUT"
}

if [ ! -f outputs/zero_shot/test_heldout_logits.npy ]; then
    step "zero-shot inference"
    python -m perception.inference.predict --data "$DATA" --model zero_shot --out outputs/zero_shot
fi

for s in $SEEDS; do
    if [ ! -f "checkpoints/segformer_seed$s/run_info.json" ]; then
        step "fine-tuning seed $s ($EPOCHS epochs)"
        python -m perception.training.train --data "$DATA" --seed "$s" --epochs "$EPOCHS" \
            --out "checkpoints/segformer_seed$s" || { echo "seed $s failed, moving on"; continue; }
    fi
    if [ ! -f "outputs/seed$s/test_heldout_logits.npy" ]; then
        step "inference with seed $s"
        python -m perception.inference.predict --data "$DATA" \
            --model "checkpoints/segformer_seed$s/best" --out "outputs/seed$s"
    fi
    evaluate
done

step "all done. Open $OUT/report.html"
rm -f "$OUT/overnight.pid"
