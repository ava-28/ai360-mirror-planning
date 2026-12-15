#!/bin/bash
# Bundle the perception code and dataset v1 for Colab.
#   bash scripts/pack_for_colab.sh             code + data  -> data/processed/ai360_colab.zip  (~365 MB)
#   bash scripts/pack_for_colab.sh --code      code only    -> data/processed/ai360_code.zip   (small)
# Upload the zip(s) to Google Drive, folder My Drive/AI360/. The notebook unpacks the code zip
# on top of the big one, so after a code change only the small zip needs re-uploading.
set -e
cd "$(dirname "$0")/.."
code="perception calibration geometry experiments/E1_detector tests/test_calibration.py"

if [ "$1" == "--code" ]; then
    out=data/processed/ai360_code.zip
    rm -f "$out"
    zip -rq "$out" $code -x "*/__pycache__/*" "*.DS_Store" "*/.gitkeep"
else
    out=data/processed/ai360_colab.zip
    rm -f "$out"
    zip -rq "$out" $code data/rgb data/masks data/splits data/metadata \
        -x "*/__pycache__/*" "*.DS_Store" "*/.gitkeep"
fi
ls -lh "$out"
