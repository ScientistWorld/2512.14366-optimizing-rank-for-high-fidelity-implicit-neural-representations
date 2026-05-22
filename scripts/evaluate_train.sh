#!/bin/bash
# Evaluation script for the visible train slice of the INR gym benchmark.
#
# Usage:
#   bash scripts/evaluate_train.sh [<checkpoint_dir>] [<output>]
#
# Defaults:
#   checkpoint_dir: checkpoints/
#   output: scoring/scores_train.json

set -e

cd /home/user

CHECKPOINT_DIR="${1:-checkpoints}"
OUTPUT="${2:-scoring/scores_train.json}"

export TORCH_HOME=/home/user/data/downloads/torch

python3 -m eval.train.evaluate \
    --checkpoint_dir "$CHECKPOINT_DIR" \
    --output "$OUTPUT" \
    --device cuda
