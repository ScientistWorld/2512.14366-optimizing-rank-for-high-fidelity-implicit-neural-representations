#!/bin/bash
# Canonical resumable job script for the core Kodak image-overfitting claim.
#
# The paper's core claim is evaluated with three methods:
#   1. ReLU MLP + Adam
#   2. ReLU MLP + Muon
#   3. ReLU FFN + Adam
#
# Each call trains at most MAX_IMAGES_PER_RUN incomplete Kodak images, then
# refreshes artifact-backed scores.  scripts/reproduce.sh loops over this
# shard runner until the requested IMAGE_IDS are complete.
set -e

cd /home/user

CHECKPOINT_DIR="${CHECKPOINT_DIR:-/home/user/checkpoints/core_fullbatch_beta09}"
IMAGE_IDS="${IMAGE_IDS:-kodim01 kodim02 kodim03 kodim04 kodim05 kodim06 kodim07 kodim08 kodim09 kodim10 kodim11 kodim12 kodim13 kodim14 kodim15 kodim16 kodim17 kodim18 kodim19 kodim20 kodim21 kodim22 kodim23 kodim24}"
MAX_IMAGES_PER_RUN="${MAX_IMAGES_PER_RUN:-2}"

is_complete() {
  local image_id="$1"
  local method="$2"
  [ -s "$CHECKPOINT_DIR/$image_id/${method}_record.json" ] && \
    [ -s "$CHECKPOINT_DIR/$image_id/${method}_final.pt" ]
}

train_relu_mlp_adam() {
  local image_id="$1"
  python3 -m method.train \
    --image "data/kodak/${image_id}.png" \
    --arch relu_mlp \
    --optimizer adam \
    --epochs 5000 \
    --hidden_dim 300 \
    --num_layers 5 \
    --lr 0.003 \
    --batch_size 0 \
    --eval_every 500 \
    --output_dir "$CHECKPOINT_DIR/$image_id" \
    --device cuda \
    --seed 42
}

train_relu_mlp_muon() {
  local image_id="$1"
  python3 -m method.train \
    --image "data/kodak/${image_id}.png" \
    --arch relu_mlp \
    --optimizer muon \
    --epochs 5000 \
    --hidden_dim 300 \
    --num_layers 5 \
    --muon_lr 0.1 \
    --aux_lr 0.003 \
    --batch_size 0 \
    --eval_every 500 \
    --output_dir "$CHECKPOINT_DIR/$image_id" \
    --device cuda \
    --seed 42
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

completed_images=0
for image_id in $IMAGE_IDS; do
  pending=0
  for method in relu_mlp_adam relu_mlp_muon relu_ffn_adam; do
    if ! is_complete "$image_id" "$method"; then
      pending=1
    fi
  done

  if [ "$pending" -eq 0 ]; then
    echo "$image_id already complete; skipping."
    continue
  fi

  if [ "$completed_images" -ge "$MAX_IMAGES_PER_RUN" ]; then
    echo "Shard limit reached after $completed_images image(s)."
    break
  fi

  echo "=== Training incomplete core methods for $image_id ==="
  mkdir -p "$CHECKPOINT_DIR/$image_id"

  if ! is_complete "$image_id" relu_mlp_adam; then
    train_relu_mlp_adam "$image_id"
  fi
  if ! is_complete "$image_id" relu_mlp_muon; then
    train_relu_mlp_muon "$image_id"
  fi
  if ! is_complete "$image_id" relu_ffn_adam; then
    train_relu_ffn_adam "$image_id"
  fi

  completed_images=$((completed_images + 1))
done

echo "=== Refreshing artifact-backed scores ==="
bash scripts/evaluate.sh "$CHECKPOINT_DIR" /home/user/scoring/scores.json
bash scripts/evaluate_train.sh "$CHECKPOINT_DIR" /home/user/scoring/scores_train.json
bash scripts/evaluate_test.sh "$CHECKPOINT_DIR" /home/user/scoring/scores_test.json
python3 validate.py --compare
