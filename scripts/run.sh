#!/bin/bash
# GPU job: Evaluate existing best checkpoints and write scores.json.
# Each checkpoint was trained on kodim01.png only.
# Evaluation evaluates each checkpoint on its training image.
set -e
cd /home/user

echo "=== GPU: Evaluate checkpoints ==="
echo "Start: $(date)"

bash scripts/evaluate.sh checkpoints scoring/scores.json

echo ""
echo "=== Done ==="
echo "End: $(date)"
