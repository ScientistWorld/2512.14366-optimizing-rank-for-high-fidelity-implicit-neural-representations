#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# Usage:
#   bash scripts/evaluate.sh [<checkpoint_dir>] [<data_dir>] [<output>]
#
# Defaults:
#   checkpoint_dir: checkpoints/
#   data_dir: data/kodak/
#   output: scoring/scores.json

set -e

cd /home/user

CHECKPOINT_DIR="${1:-checkpoints}"
DATA_DIR="${2:-data/kodak}"
OUTPUT="${3:-scoring/scores.json}"

python3 -m eval.evaluate \
    --checkpoint_dir "$CHECKPOINT_DIR" \
    --data_dir "$DATA_DIR" \
    --output "$OUTPUT" \
    --device cuda
