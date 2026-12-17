#!/bin/bash
# All-24-image reproduction table (scoring/scores.json): every method on disk,
# baselines included, scored with the same renderer and metrics as the
# train/test slices. Not ranked; the ranked numbers come from
# scripts/evaluate_test.sh.
#
# Usage:
#   bash scripts/evaluate.sh [<checkpoint_dir>] [<output>] [--freeze_baselines]
#
# --freeze_baselines also rewrites eval/{train,test}/baselines.json from the
# baseline rows found on disk (gym construction only).
set -e

cd /home/user

CHECKPOINT_DIR="${1:-checkpoints}"
OUTPUT="${2:-scoring/scores.json}"
EXTRA="${3:-}"

export TORCH_HOME=/home/user/data/downloads/torch

python3 -m eval.evaluate \
    --checkpoint_dir "$CHECKPOINT_DIR" \
    --output "$OUTPUT" \
    --device cuda $EXTRA
