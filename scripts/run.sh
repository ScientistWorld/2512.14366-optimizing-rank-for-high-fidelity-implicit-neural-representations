#!/bin/bash
# Re-run the core Kodak image-overfitting claim after the audit fixes:
# Muon is applied only to hidden-layer weights, with input/output weights and
# biases handled by auxiliary Adam, matching the paper's optimizer setup.
set -e
cd /home/user

CORE_DIR="checkpoints/fixed_core/kodim01"
mkdir -p "$CORE_DIR"

echo "=== Verifying Muon parameter split ==="
python3 - <<'PY'
from method.inr import create_model
from method.train import get_optimizer

class Args:
    optimizer = 'muon'
    muon_lr = 0.1
    aux_lr = 0.003

model = create_model('relu_mlp', hidden_dim=300, num_layers=5, out_dim=3)
optimizer = get_optimizer(model, Args())
muon_shapes = [tuple(p.shape) for p in optimizer.param_groups[0]['params']]
aux_shapes = [tuple(p.shape) for p in optimizer.param_groups[1]['params']]
print('Muon group:', muon_shapes)
print('Aux Adam group count:', len(aux_shapes))
assert muon_shapes == [(300, 300), (300, 300), (300, 300)]
PY

echo "=== Training ReLU MLP + Adam baseline on real Kodak kodim01 ==="
python3 -m method.train \
    --image data/kodak/kodim01.png \
    --arch relu_mlp \
    --optimizer adam \
    --epochs 5000 \
    --hidden_dim 300 \
    --num_layers 5 \
    --lr 0.003 \
    --batch_size 4096 \
    --eval_every 500 \
    --output_dir "$CORE_DIR" \
    --device cuda \
    --seed 42

echo "=== Training ReLU MLP + Muon on real Kodak kodim01 ==="
python3 -m method.train \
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
    --output_dir "$CORE_DIR" \
    --device cuda \
    --seed 42

echo "=== Training ReLU FFN + Adam baseline on real Kodak kodim01 ==="
python3 -m method.train \
    --image data/kodak/kodim01.png \
    --arch relu_ffn \
    --optimizer adam \
    --epochs 5000 \
    --hidden_dim 256 \
    --num_frequencies 256 \
    --lr 0.003 \
    --batch_size 4096 \
    --eval_every 500 \
    --output_dir "$CORE_DIR" \
    --device cuda \
    --seed 42

echo "=== Evaluating fixed core-claim artifacts ==="
bash scripts/evaluate.sh "$CORE_DIR" scoring/scores.json

echo "=== Validating workspace ==="
python3 validate.py --compare
