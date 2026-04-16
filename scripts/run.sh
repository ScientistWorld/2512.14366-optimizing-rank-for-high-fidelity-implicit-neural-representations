#!/bin/bash
# Quick test: train relu_mlp with Adam and Muon for 500 epochs on kodim01
# to verify the full-batch pipeline works and results are plausible.
set -e
cd /home/user

echo "=== Pipeline Test: 500 epochs full-batch on kodim01 ==="
echo "Start: $(date)"

mkdir -p checkpoints/kodim01

# ReLU MLP + Adam: LR=0.003 (paper Table 7), 500 epochs
echo "--- relu_mlp + Adam (500 epochs) ---"
python3 -m method.train \
    --image data/kodak/kodim01.png \
    --arch relu_mlp --optimizer adam \
    --lr 0.003 --epochs 500 --batch_size 0 \
    --eval_every 100 --no_lpips \
    --output_dir checkpoints/kodim01 --seed 42

# ReLU MLP + Muon: Aux=0.003, Muon LR=0.1 (paper Table 7), 500 epochs
echo "--- relu_mlp + Muon (500 epochs) ---"
python3 -m method.train \
    --image data/kodak/kodim01.png \
    --arch relu_mlp --optimizer muon \
    --aux_lr 0.003 --muon_lr 0.1 --epochs 500 --batch_size 0 \
    --eval_every 100 --no_lpips \
    --output_dir checkpoints/kodim01 --seed 42

echo "=== Test complete ==="
echo "End: $(date)"
