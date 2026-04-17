#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# Each checkpoint is trained on a single image (single-image overfitting).
# This script evaluates each checkpoint on ITS training image, computing
# PSNR, SSIM, and LPIPS metrics.
#
# Usage:
#   bash scripts/evaluate.sh [<checkpoint_dir>] [<output>]
#
# Defaults:
#   checkpoint_dir: checkpoints/
#   output: scoring/scores.json

set -e

cd /home/user

CHECKPOINT_DIR="${1:-checkpoints}"
OUTPUT="${2:-scoring/scores.json}"

export TORCH_HOME=/home/user/data/downloads/torch

python3 -m eval.evaluate \
    --checkpoint_dir "$CHECKPOINT_DIR" \
    --output "$OUTPUT" \
    --device cuda
