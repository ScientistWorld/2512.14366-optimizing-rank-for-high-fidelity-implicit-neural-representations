#!/bin/bash
# Regenerate the corrected Kodak image-overfitting comparison after the audit
# fixes: paper/official layer depths, full-batch image fitting, and Muon only
# on hidden-layer weights with input/output weights and biases handled by Adam.
# This writes a fresh beta-0.9 artifact tree and resumes safely if interrupted.
set -e
cd /home/user

CORE_ROOT="checkpoints/core_fullbatch_beta09"
mkdir -p "$CORE_ROOT"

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
num_params = sum(p.numel() for p in model.parameters())
muon_shapes = [tuple(p.shape) for p in optimizer.param_groups[0]['params']]
aux_shapes = [tuple(p.shape) for p in optimizer.param_groups[1]['params']]
print('ReLU MLP params:', num_params)
print('Muon group:', muon_shapes)
print('Aux Adam group count:', len(aux_shapes))
assert num_params == 272703
assert muon_shapes == [(300, 300), (300, 300), (300, 300)]
assert len(aux_shapes) == 7
assert optimizer.param_groups[0]['beta'] == 0.9
assert optimizer.param_groups[1]['adam_betas'] == (0.9, 0.999)

ffn = create_model('relu_ffn', hidden_dim=256, num_frequencies=256, out_dim=3)
ffn_params = sum(p.numel() for p in ffn.parameters())
print('ReLU FFN params:', ffn_params)
assert ffn_params == 264195
PY

train_if_missing() {
    local image_id="$1"
    local arch="$2"
    local optimizer="$3"
    local record="$CORE_ROOT/$image_id/${arch}_${optimizer}_record.json"

    if [ -f "$record" ]; then
        echo "=== Skipping $arch + $optimizer on $image_id; record already exists ==="
        return
    fi

    mkdir -p "$CORE_ROOT/$image_id"
    echo "=== Training $arch + $optimizer on real Kodak $image_id ==="
    if [ "$arch" = "relu_mlp" ] && [ "$optimizer" = "adam" ]; then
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
            --output_dir "$CORE_ROOT/$image_id" \
            --device cuda \
            --seed 42 \
            --no_lpips
    elif [ "$arch" = "relu_mlp" ] && [ "$optimizer" = "muon" ]; then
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
            --output_dir "$CORE_ROOT/$image_id" \
            --device cuda \
            --seed 42 \
            --no_lpips
    elif [ "$arch" = "relu_ffn" ] && [ "$optimizer" = "adam" ]; then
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
            --output_dir "$CORE_ROOT/$image_id" \
            --device cuda \
            --seed 42 \
            --no_lpips
    else
        echo "Unsupported training configuration: $arch $optimizer" >&2
        exit 2
    fi
}

for image_id in \
    kodim01 kodim02 kodim03 kodim04 kodim05 kodim06 \
    kodim07 kodim08 kodim09 kodim10 kodim11 kodim12; do
    train_if_missing "$image_id" relu_mlp adam
    train_if_missing "$image_id" relu_mlp muon
    train_if_missing "$image_id" relu_ffn adam
done

echo "=== Evaluating beta-0.9 Kodak artifacts ==="
bash scripts/evaluate.sh "$CORE_ROOT" scoring/scores.json

echo "=== Validating workspace ==="
python3 validate.py --compare
