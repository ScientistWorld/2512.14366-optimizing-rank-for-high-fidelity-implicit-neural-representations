#!/bin/bash
# Quick validation: core 4 configs (relu_mlp, relu_ffn × adam/muon) on kodim01
# Using paper's best LRs from Table 7, 1000 epochs for speed
set -e
cd /home/user

echo "=== Quick Core Claim Validation ==="
echo "Start: $(date)"

mkdir -p checkpoints

EPOCHS=1000

echo "--- relu_mlp + Adam (LR=0.003) ---"
python3 -m method.train --image data/kodak/kodim01.png --arch relu_mlp --optimizer adam \
    --epochs $EPOCHS --lr 0.003 --hidden_dim 300 --num_layers 5 --batch_size 4096 \
    --eval_every 500 --no_lpips --output_dir checkpoints --seed 42

echo "--- relu_mlp + Muon (Aux=0.003, MuonLR=0.1) ---"
python3 -m method.train --image data/kodak/kodim01.png --arch relu_mlp --optimizer muon \
    --epochs $EPOCHS --muon_lr 0.1 --aux_lr 0.003 --hidden_dim 300 --num_layers 5 --batch_size 4096 \
    --eval_every 500 --no_lpips --output_dir checkpoints --seed 42

echo "--- relu_ffn + Adam (LR=0.003) ---"
python3 -m method.train --image data/kodak/kodim01.png --arch relu_ffn --optimizer adam \
    --epochs $EPOCHS --lr 0.003 --hidden_dim 256 --batch_size 4096 \
    --eval_every 500 --no_lpips --output_dir checkpoints --seed 42

echo "--- relu_ffn + Muon (Aux=0.01, MuonLR=0.1) ---"
python3 -m method.train --image data/kodak/kodim01.png --arch relu_ffn --optimizer muon \
    --epochs $EPOCHS --muon_lr 0.1 --aux_lr 0.01 --hidden_dim 256 --batch_size 4096 \
    --eval_every 500 --no_lpips --output_dir checkpoints --seed 42

echo "--- gaussian_mlp + Adam (LR=0.003) ---"
python3 -m method.train --image data/kodak/kodim01.png --arch gaussian_mlp --optimizer adam \
    --epochs $EPOCHS --lr 0.003 --hidden_dim 300 --num_layers 5 --batch_size 4096 \
    --eval_every 500 --no_lpips --output_dir checkpoints --seed 42

echo "--- gaussian_mlp + Muon (Aux=0.003, MuonLR=0.01) ---"
python3 -m method.train --image data/kodak/kodim01.png --arch gaussian_mlp --optimizer muon \
    --epochs $EPOCHS --muon_lr 0.01 --aux_lr 0.003 --hidden_dim 300 --num_layers 5 --batch_size 4096 \
    --eval_every 500 --no_lpips --output_dir checkpoints --seed 42

echo "--- siren + Adam (LR=0.001) ---"
python3 -m method.train --image data/kodak/kodim01.png --arch siren --optimizer adam \
    --epochs $EPOCHS --lr 0.001 --hidden_dim 300 --num_layers 5 --batch_size 4096 \
    --eval_every 500 --no_lpips --output_dir checkpoints --seed 42

echo "--- siren + Muon (Aux=0.001, MuonLR=0.003) ---"
python3 -m method.train --image data/kodak/kodim01.png --arch siren --optimizer muon \
    --epochs $EPOCHS --muon_lr 0.003 --aux_lr 0.001 --hidden_dim 300 --num_layers 5 --batch_size 4096 \
    --eval_every 500 --no_lpips --output_dir checkpoints --seed 42

echo ""
echo "=== Evaluate ==="
python3 -m eval.evaluate --checkpoint_dir checkpoints --output scoring/scores.json --device cuda

echo "=== Done ==="
echo "End: $(date)"
