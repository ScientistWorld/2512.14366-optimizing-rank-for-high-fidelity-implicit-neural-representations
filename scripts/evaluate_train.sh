#!/bin/bash
# Visible train slice: score every method on disk on the odd-numbered Kodak
# images, with the same contract and rules as the hidden test slice.
#
# Usage:
#   bash scripts/evaluate_train.sh [<checkpoint_dir>] [<output>]
#
# Defaults:
#   checkpoint_dir: checkpoints/   (searched recursively for *_record.json)
#   output:         scoring/scores_train.json
set -u

cd /home/user

CHECKPOINT_DIR="${1:-checkpoints}"
OUTPUT="${2:-scoring/scores_train.json}"

export TORCH_HOME=/home/user/data/downloads/torch

rm -f "$OUTPUT"
timeout 7200 python3 -m eval.train.evaluate \
    --checkpoint_dir "$CHECKPOINT_DIR" \
    --output "$OUTPUT" \
    --device cuda
rc=$?
if [ ! -s "$OUTPUT" ]; then
    python3 -m eval.train.failed --output "$OUTPUT" \
        --reason "evaluator exited with code $rc before writing scores"
fi
exit 0
