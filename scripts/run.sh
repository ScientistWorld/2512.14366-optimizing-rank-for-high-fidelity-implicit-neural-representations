#!/bin/bash
# Next submitted job: add a secondary ReLU FFN + Muon Table 1 shard.
set -e

cd /home/user

IMAGE_IDS="${IMAGE_IDS:-kodim01 kodim02}" \
MAX_IMAGES_PER_RUN="${MAX_IMAGES_PER_RUN:-2}" \
CHECKPOINT_DIR="${CHECKPOINT_DIR:-/home/user/checkpoints/core_fullbatch_beta09}" \
  bash scripts/run_secondary_relu_ffn_muon.sh
