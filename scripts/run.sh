#!/bin/bash
# Test job: Quick validation of Muon optimizer on single Kodak image.
# Tests: ReLU MLP + Muon vs ReLU MLP + Adam on kodim01.png
#
set -e

cd /home/user

echo "=== GPU Test: Muon vs Adam on INR ==="
echo "GPU available: $CUDA_VISIBLE_DEVICES"

# Quick test: 500 epochs (instead of 5000) on single image
# This verifies the pipeline works end-to-end

# Test 1: ReLU MLP + Adam (baseline)
echo "[Test 1] ReLU MLP + Adam..."
python -m method.train \
    --image data/kodak/kodim01.png \
    --arch relu_mlp \
    --optimizer adam \
    --epochs 500 \
    --hidden_dim 300 \
    --num_layers 5 \
    --lr 0.003 \
    --batch_size 8192 \
    --eval_every 100 \
    --output_dir checkpoints \
    --device cuda \
    --seed 42

# Test 2: ReLU MLP + Muon (core claim)
echo "[Test 2] ReLU MLP + Muon..."
python -m method.train \
    --image data/kodak/kodim01.png \
    --arch relu_mlp \
    --optimizer muon \
    --epochs 500 \
    --hidden_dim 300 \
    --num_layers 5 \
    --muon_lr 0.1 \
    --aux_lr 0.003 \
    --batch_size 8192 \
    --eval_every 100 \
    --output_dir checkpoints \
    --device cuda \
    --seed 42

echo ""
echo "=== Quick test complete ==="
echo "Checkpoints saved in checkpoints/"
echo ""
echo "To run full evaluation on all 24 images:"
echo "  bash scripts/evaluate.sh"
