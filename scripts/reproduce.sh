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
# artifact-backed evaluation, and scoring/validation at the end. The job-sized
# runner processes at most MAX_IMAGES_PER_RUN pending Kodak images per call, so
# loop until every requested image is complete.
IMAGE_IDS="${IMAGE_IDS:-kodim01 kodim02 kodim03 kodim04 kodim05 kodim06 kodim07 kodim08 kodim09 kodim10 kodim11 kodim12 kodim13 kodim14 kodim15 kodim16 kodim17 kodim18 kodim19 kodim20 kodim21 kodim22 kodim23 kodim24}"
MAX_IMAGES_PER_RUN="${MAX_IMAGES_PER_RUN:-4}"

while true; do
  IMAGE_IDS="$IMAGE_IDS" MAX_IMAGES_PER_RUN="$MAX_IMAGES_PER_RUN" bash scripts/run.sh

  if python3 - <<'PY'
import os

root = 'checkpoints/core_fullbatch_beta09'
image_ids = os.environ['IMAGE_IDS'].split()
methods = ('relu_mlp_adam', 'relu_mlp_muon', 'relu_ffn_adam')

for image_id in image_ids:
    for method in methods:
        if not os.path.exists(f'{root}/{image_id}/{method}_record.json'):
            raise SystemExit(1)
        if not os.path.exists(f'{root}/{image_id}/{method}_final.pt'):
            raise SystemExit(1)
raise SystemExit(0)
PY
  then
    break
  fi
done

echo ""
echo "=== Reproduction complete ==="
echo "Results written to scoring/scores.json"
