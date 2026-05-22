#!/bin/bash
# Run the visible train and held-out test evaluators against the final
# reproduction artifacts.  The evaluators enumerate every method record under
# the checkpoint directory; no method name is passed here.
set -e

cd /home/user

CHECKPOINT_DIR="${CHECKPOINT_DIR:-/home/user/checkpoints/core_fullbatch_beta09}"

bash scripts/evaluate_train.sh "$CHECKPOINT_DIR" /home/user/scoring/scores_train.json
bash scripts/evaluate_test.sh "$CHECKPOINT_DIR" /home/user/scoring/scores_test.json
