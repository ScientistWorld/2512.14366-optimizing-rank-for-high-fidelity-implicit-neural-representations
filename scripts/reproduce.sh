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

# scripts/run.sh is the canonical audited core-claim reproduction:
# real Kodak images, paper-depth models, full-batch training, Muon beta=0.9,
# artifact-backed evaluation, and scoring/validation at the end.
bash scripts/run.sh

echo ""
echo "=== Reproduction complete ==="
echo "Results written to scoring/scores.json"
