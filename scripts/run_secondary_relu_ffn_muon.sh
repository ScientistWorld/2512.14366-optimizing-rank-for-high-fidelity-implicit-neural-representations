#!/bin/bash
# Resumable secondary Table 1 shard: ReLU FFN + Muon versus ReLU FFN + Adam.
#
# The core reproduction already covers all 24 Kodak images for ReLU MLP Adam,
# ReLU MLP Muon, and ReLU FFN Adam. This script adds the paper's next closest
# image-overfitting architecture claim in bounded shards so partial sweeps do
# not disturb the completed core aggregate.
set -e

cd /home/user

CHECKPOINT_DIR="${CHECKPOINT_DIR:-/home/user/checkpoints/core_fullbatch_beta09}"
IMAGE_IDS="${IMAGE_IDS:-kodim01 kodim02}"
MAX_IMAGES_PER_RUN="${MAX_IMAGES_PER_RUN:-2}"

is_complete() {
  local image_id="$1"
  local method="$2"
  [ -s "$CHECKPOINT_DIR/$image_id/${method}_record.json" ] && \
    [ -s "$CHECKPOINT_DIR/$image_id/${method}_final.pt" ]
}

train_relu_ffn_adam() {
  local image_id="$1"
  python3 -m method.train \
    --image "data/kodak/${image_id}.png" \
    --arch relu_ffn \
    --optimizer adam \
    --epochs 5000 \
    --hidden_dim 256 \
    --num_frequencies 256 \
    --lr 0.003 \
    --batch_size 0 \
    --eval_every 500 \
    --output_dir "$CHECKPOINT_DIR/$image_id" \
    --device cuda \
    --seed 42
}

train_relu_ffn_muon() {
  local image_id="$1"
  python3 -m method.train \
    --image "data/kodak/${image_id}.png" \
    --arch relu_ffn \
    --optimizer muon \
    --epochs 5000 \
    --hidden_dim 256 \
    --num_frequencies 256 \
    --muon_lr 0.1 \
    --aux_lr 0.01 \
    --batch_size 0 \
    --eval_every 500 \
    --output_dir "$CHECKPOINT_DIR/$image_id" \
    --device cuda \
    --seed 42
}

completed_images=0
for image_id in $IMAGE_IDS; do
  if is_complete "$image_id" relu_ffn_adam && is_complete "$image_id" relu_ffn_muon; then
    echo "$image_id ReLU FFN secondary comparison already complete; skipping."
    continue
  fi

  if [ "$completed_images" -ge "$MAX_IMAGES_PER_RUN" ]; then
    echo "Secondary shard limit reached after $completed_images image(s)."
    break
  fi

  echo "=== Training ReLU FFN secondary methods for $image_id ==="
  mkdir -p "$CHECKPOINT_DIR/$image_id"

  if ! is_complete "$image_id" relu_ffn_adam; then
    train_relu_ffn_adam "$image_id"
  fi
  if ! is_complete "$image_id" relu_ffn_muon; then
    train_relu_ffn_muon "$image_id"
  fi

  completed_images=$((completed_images + 1))
done

echo "=== Refreshing artifact-backed scores ==="
bash scripts/evaluate.sh "$CHECKPOINT_DIR" /home/user/scoring/scores.json
bash scripts/evaluate_train.sh "$CHECKPOINT_DIR" /home/user/scoring/scores_train.json
bash scripts/evaluate_test.sh "$CHECKPOINT_DIR" /home/user/scoring/scores_test.json
python3 validate.py --compare
