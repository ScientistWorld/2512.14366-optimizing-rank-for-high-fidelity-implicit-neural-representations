#!/bin/bash
# Run baseline (Adam optimizer) experiments for INR training.
#
# Usage:
#   bash scripts/baseline.sh

set -e

cd /home/user

echo "=== Running Adam baseline INR experiments ==="

# Train ReLU MLP + Adam (baseline for core claim comparison)
echo "[1/3] Training ReLU MLP with Adam..."
python -m method.train \
    --image data/kodak/kodim01.png \
    --arch relu_mlp \
    --optimizer adam \
    --epochs 5000 \
    --hidden_dim 300 \
    --num_layers 5 \
    --lr 0.003 \
    --batch_size 4096 \
    --eval_every 500 \
    --output_dir checkpoints \
    --device cuda \
    --seed 42 &

# Train ReLU FFN + Adam (target for core claim)
echo "[2/3] Training ReLU FFN with Adam..."
python -m method.train \
    --image data/kodak/kodim01.png \
    --arch relu_ffn \
    --optimizer adam \
    --epochs 5000 \
    --hidden_dim 256 \
    --num_frequencies 256 \
    --lr 0.003 \
    --batch_size 4096 \
    --eval_every 500 \
    --output_dir checkpoints \
    --device cuda \
    --seed 42 &

# Train SIREN + Adam (strong baseline)
echo "[3/3] Training SIREN with Adam..."
python -m method.train \
    --image data/kodak/kodim01.png \
    --arch siren \
    --optimizer adam \
    --epochs 5000 \
    --hidden_dim 300 \
    --num_layers 5 \
    --omega0 40.0 \
    --omega_hidden 40.0 \
    --lr 0.001 \
    --batch_size 4096 \
    --eval_every 500 \
    --output_dir checkpoints \
    --device cuda \
    --seed 42 &

# Wait for all background jobs
echo "Waiting for baseline training jobs to complete..."
wait

echo "All Adam baseline training jobs complete!"
echo ""
echo "Now evaluating on all Kodak images..."
bash scripts/evaluate.sh
