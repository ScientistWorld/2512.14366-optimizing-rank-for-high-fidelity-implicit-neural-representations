#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
set -e

cd /home/user

echo "=== End-to-End INR Reproduction ==="

# Step 1: Run baselines
echo ""
echo "=== Step 1: Running baselines (Adam optimizer) ==="
bash scripts/baseline.sh

# Step 2: Run Muon method
echo ""
echo "=== Step 2: Running Muon method ==="
bash scripts/method.sh

# Step 3: Final evaluation and scoring
echo ""
echo "=== Step 3: Final scoring ==="
python -m eval.evaluate \
    --checkpoint_dir checkpoints \
    --data_dir data/kodak \
    --output scoring/scores.json \
    --device cuda

echo ""
echo "=== Reproduction complete ==="
echo "Results written to scoring/scores.json"
