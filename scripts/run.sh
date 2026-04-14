#!/bin/bash
# GPU job: Quick re-evaluation of existing best checkpoints.
# The last run trained with corrected Muon optimizer but evaluation
# used wrong (*_final.pt instead of *_best.pt) checkpoints.
# This re-run evaluates the ACTUAL best checkpoints.
set -e

cd /home/user

echo "=== GPU: Re-evaluating best checkpoints ==="
echo "Start: $(date)"

bash scripts/evaluate.sh

echo ""
echo "=== Done ==="
echo "End: $(date)"