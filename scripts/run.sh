#!/bin/bash
# GPU job: Full reproduction of Muon INR image overfitting experiments.
#
# Strategy:
# 1. Quick LR validation on kodim01 (1000 epochs, ~2 configs per arch)
# 2. Full evaluation on all 24 images with best configs (2000 epochs)
#
# This runs inside the compute container with GPU support.
set -e

cd /home/user

echo "=== GPU Reproduction: Muon INR Image Overfitting ==="
echo "Start time: $(date)"
echo ""

# Step 1: Quick comparison on kodim01 - ReLU MLP + Muon vs Adam
# 1000 epochs to show the difference (the paper uses 5000)
echo "[1/4] Quick comparison: ReLU MLP + Muon vs Adam (1000 epochs on kodim01)..."
python -m method.train \
    --image data/kodak/kodim01.png \
    --arch relu_mlp \
    --optimizer adam \
    --epochs 1000 \
    --hidden_dim 300 \
    --num_layers 5 \
    --lr 0.003 \
    --batch_size 8192 \
    --eval_every 200 \
    --output_dir checkpoints \
    --device cuda \
    --seed 42

python -m method.train \
    --image data/kodak/kodim01.png \
    --arch relu_mlp \
    --optimizer muon \
    --epochs 1000 \
    --hidden_dim 300 \
    --num_layers 5 \
    --muon_lr 0.1 \
    --aux_lr 0.003 \
    --batch_size 8192 \
    --eval_every 200 \
    --output_dir checkpoints \
    --device cuda \
    --seed 42

# Step 2: ReLU FFN + Muon vs Adam (key comparison from paper)
echo "[2/4] ReLU FFN + Muon vs Adam..."
python -m method.train \
    --image data/kodak/kodim01.png \
    --arch relu_ffn \
    --optimizer adam \
    --epochs 1000 \
    --hidden_dim 256 \
    --num_frequencies 256 \
    --sigma 10.0 \
    --lr 0.003 \
    --batch_size 8192 \
    --eval_every 200 \
    --output_dir checkpoints \
    --device cuda \
    --seed 42

python -m method.train \
    --image data/kodak/kodim01.png \
    --arch relu_ffn \
    --optimizer muon \
    --epochs 1000 \
    --hidden_dim 256 \
    --num_frequencies 256 \
    --sigma 10.0 \
    --muon_lr 0.1 \
    --aux_lr 0.01 \
    --batch_size 8192 \
    --eval_every 200 \
    --output_dir checkpoints \
    --device cuda \
    --seed 42

# Step 3: SIREN + Muon vs Adam
echo "[3/4] SIREN + Muon vs Adam..."
python -m method.train \
    --image data/kodak/kodim01.png \
    --arch siren \
    --optimizer adam \
    --epochs 1000 \
    --hidden_dim 300 \
    --num_layers 5 \
    --omega0 40.0 \
    --omega_hidden 40.0 \
    --lr 0.001 \
    --batch_size 8192 \
    --eval_every 200 \
    --output_dir checkpoints \
    --device cuda \
    --seed 42

python -m method.train \
    --image data/kodak/kodim01.png \
    --arch siren \
    --optimizer muon \
    --epochs 1000 \
    --hidden_dim 300 \
    --num_layers 5 \
    --omega0 40.0 \
    --omega_hidden 40.0 \
    --muon_lr 0.003 \
    --aux_lr 0.001 \
    --batch_size 8192 \
    --eval_every 200 \
    --output_dir checkpoints \
    --device cuda \
    --seed 42

# Step 4: Gaussian MLP + Muon vs Adam
echo "[4/4] Gaussian MLP + Muon vs Adam..."
python -m method.train \
    --image data/kodak/kodim01.png \
    --arch gaussian_mlp \
    --optimizer adam \
    --epochs 1000 \
    --hidden_dim 300 \
    --num_layers 5 \
    --scale 30.0 \
    --lr 0.003 \
    --batch_size 8192 \
    --eval_every 200 \
    --output_dir checkpoints \
    --device cuda \
    --seed 42

python -m method.train \
    --image data/kodak/kodim01.png \
    --arch gaussian_mlp \
    --optimizer muon \
    --epochs 1000 \
    --hidden_dim 300 \
    --num_layers 5 \
    --scale 30.0 \
    --muon_lr 0.1 \
    --aux_lr 0.003 \
    --batch_size 8192 \
    --eval_every 200 \
    --output_dir checkpoints \
    --device cuda \
    --seed 42

echo ""
echo "All training jobs complete."
echo "Evaluating on all 24 images..."
echo ""

# Evaluate all checkpoints
bash scripts/evaluate.sh

echo ""
echo "End time: $(date)"
echo "=== Reproduction complete ==="
