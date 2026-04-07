#!/bin/bash
# Run the paper's proposed method: Muon optimizer for INR training.
#
# Trains key architectures with Muon optimizer on Kodak dataset.
# Then calls evaluate.sh to score the results.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

echo "=== Running Muon INR experiments ==="

# Train ReLU MLP + Muon (core claim: main result)
echo "[1/6] Training ReLU MLP with Muon..."
python -m method.train \
    --image data/kodak/kodim01.png \
    --arch relu_mlp \
    --optimizer muon \
    --epochs 5000 \
    --hidden_dim 300 \
    --num_layers 5 \
    --muon_lr 0.1 \
    --aux_lr 0.003 \
    --batch_size 4096 \
    --eval_every 500 \
    --output_dir checkpoints \
    --device cuda \
    --seed 42 &

# Train ReLU FFN + Muon
echo "[2/6] Training ReLU FFN with Muon..."
python -m method.train \
    --image data/kodak/kodim01.png \
    --arch relu_ffn \
    --optimizer muon \
    --epochs 5000 \
    --hidden_dim 256 \
    --num_frequencies 256 \
    --muon_lr 0.1 \
    --aux_lr 0.01 \
    --batch_size 4096 \
    --eval_every 500 \
    --output_dir checkpoints \
    --device cuda \
    --seed 42 &

# Train Gaussian MLP + Muon
echo "[3/6] Training Gaussian MLP with Muon..."
python -m method.train \
    --image data/kodak/kodim01.png \
    --arch gaussian_mlp \
    --optimizer muon \
    --epochs 5000 \
    --hidden_dim 300 \
    --num_layers 5 \
    --scale 30.0 \
    --muon_lr 0.1 \
    --aux_lr 0.003 \
    --batch_size 4096 \
    --eval_every 500 \
    --output_dir checkpoints \
    --device cuda \
    --seed 42 &

# Train SIREN + Muon
echo "[4/6] Training SIREN with Muon..."
python -m method.train \
    --image data/kodak/kodim01.png \
    --arch siren \
    --optimizer muon \
    --epochs 5000 \
    --hidden_dim 300 \
    --num_layers 5 \
    --omega0 40.0 \
    --omega_hidden 40.0 \
    --muon_lr 0.003 \
    --aux_lr 0.001 \
    --batch_size 4096 \
    --eval_every 500 \
    --output_dir checkpoints \
    --device cuda \
    --seed 42 &

# Train WIRE + Muon
echo "[5/6] Training WIRE with Muon..."
python -m method.train \
    --image data/kodak/kodim01.png \
    --arch wire \
    --optimizer muon \
    --epochs 5000 \
    --hidden_dim 300 \
    --num_layers 5 \
    --sigma_wire 10.0 \
    --omega_wire 20.0 \
    --muon_lr 0.01 \
    --aux_lr 0.0003 \
    --batch_size 4096 \
    --eval_every 500 \
    --output_dir checkpoints \
    --device cuda \
    --seed 42 &

# Train FINER + Muon
echo "[6/6] Training FINER with Muon..."
python -m method.train \
    --image data/kodak/kodim01.png \
    --arch finer \
    --optimizer muon \
    --epochs 5000 \
    --hidden_dim 300 \
    --num_layers 5 \
    --omega0 40.0 \
    --omega_hidden 40.0 \
    --muon_lr 0.001 \
    --aux_lr 0.003 \
    --batch_size 4096 \
    --eval_every 500 \
    --output_dir checkpoints \
    --device cuda \
    --seed 42 &

# Wait for all background jobs
echo "Waiting for training jobs to complete..."
wait

echo "All Muon training jobs complete!"
echo ""
echo "Now evaluating on all Kodak images..."
bash scripts/evaluate.sh
