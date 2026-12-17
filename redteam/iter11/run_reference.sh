#!/bin/bash
# Reference pipeline for the Kodak INR gym (resumable).
#
# Fits, for every Kodak image, the four reference rows (seed 42, 5000 full-batch
# steps, cosine annealing to 1e-6, learning rates from the paper's Table 7):
#   relu_mlp_adam   5-layer width-300 ReLU MLP, Adam (lr 3e-3)        [baseline]
#   relu_mlp_muon   same MLP, Muon 0.1 on hidden matrices, Adam 3e-3  [scored row]
#   relu_ffn_adam   fixed Fourier features + 4-layer width-256 MLP, Adam 3e-3 [baseline]
#   relu_ffn_muon   same FFN, Muon 0.1, Adam 1e-2                      [scored row]
# then converts any format-1 records, scores everything and validates.
#
# Environment knobs:
#   IMAGE_IDS   images to fit (default: all 24)
#   DEVICE      torch device for training (default: cuda)
#   TRAIN_ONLY  1 = stop after training (used to split the work across GPUs)
set -e

cd /home/user

CHECKPOINT_DIR="${CHECKPOINT_DIR:-/home/user/checkpoints/core_fullbatch_beta09}"
IMAGE_IDS="${IMAGE_IDS:-kodim01 kodim02 kodim03 kodim04 kodim05 kodim06 kodim07 kodim08 kodim09 kodim10 kodim11 kodim12 kodim13 kodim14 kodim15 kodim16 kodim17 kodim18 kodim19 kodim20 kodim21 kodim22 kodim23 kodim24}"
DEVICE="${DEVICE:-cuda}"
TRAIN_ONLY="${TRAIN_ONLY:-0}"

COMMON="--epochs 5000 --batch_size 0 --eval_every 500 --seed 42 --no_lpips --device $DEVICE"

# Fits made before method.train wrote format-2 records are converted in place
# (same weights; no retraining).
python3 -m method.export_records --checkpoint_dir "$CHECKPOINT_DIR" > /dev/null 2>&1 || true

is_complete() {
  local dir="$1" method="$2"
  [ -s "$dir/${method}_record.json" ] && [ -s "$dir/${method}_weights.pt" ] && [ -s "$dir/${method}_final.pt" ]
}

fit() {
  local image_id="$1" method="$2"
  local out="$CHECKPOINT_DIR/$image_id"
  is_complete "$out" "$method" && return 0
  mkdir -p "$out"
  case "$method" in
    relu_mlp_adam) args="--arch relu_mlp --optimizer adam --hidden_dim 300 --num_layers 5 --lr 0.003" ;;
    relu_mlp_muon) args="--arch relu_mlp --optimizer muon --hidden_dim 300 --num_layers 5 --muon_lr 0.1 --aux_lr 0.003" ;;
    relu_ffn_adam) args="--arch relu_ffn --optimizer adam --hidden_dim 256 --num_frequencies 256 --lr 0.003" ;;
    relu_ffn_muon) args="--arch relu_ffn --optimizer muon --hidden_dim 256 --num_frequencies 256 --muon_lr 0.1 --aux_lr 0.01" ;;
  esac
  echo "=== $image_id $method ==="
  python3 -m method.train --image "data/kodak/${image_id}.png" $args $COMMON --output_dir "$out" \
    > "$out/${method}_train.log" 2>&1
}

for image_id in $IMAGE_IDS; do
  for method in relu_mlp_adam relu_mlp_muon relu_ffn_adam relu_ffn_muon; do
    fit "$image_id" "$method"
  done
done

[ "$TRAIN_ONLY" = "1" ] && exit 0

echo "=== Scoring ==="
# All-24 reproduction table; also freezes the baseline rows for train/test.
bash scripts/evaluate.sh checkpoints scoring/scores.json --freeze_baselines
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python3 validate.py --post-design
