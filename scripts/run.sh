#!/bin/bash
# Export existing INR checkpoints into method-agnostic prediction records,
# evaluate those records, and validate the scoring schema.
set -e
cd /home/user

echo "=== Exporting checkpoint predictions ==="
python3 -m method.export_records \
    --checkpoint_dir checkpoints \
    --device cuda

echo "=== Evaluating prediction records ==="
bash scripts/evaluate.sh checkpoints scoring/scores.json

echo "=== Validating workspace ==="
python3 validate.py --compare
