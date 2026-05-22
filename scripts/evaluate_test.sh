#!/bin/bash
# Evaluation script for the held-out test slice of the INR gym benchmark.
#
# Usage:
#   bash scripts/evaluate_test.sh [<checkpoint_dir>] [<output>]
#
# Defaults:
#   checkpoint_dir: checkpoints/
#   output: scoring/scores_test.json

set -e

cd /home/user

CHECKPOINT_DIR="${1:-checkpoints}"
OUTPUT="${2:-scoring/scores_test.json}"

export TORCH_HOME=/home/user/data/downloads/torch

python3 -m eval.test.evaluate \
    --checkpoint_dir "$CHECKPOINT_DIR" \
    --output "$OUTPUT" \
    --required_scores scoring/scores_train.json \
    --device cuda
