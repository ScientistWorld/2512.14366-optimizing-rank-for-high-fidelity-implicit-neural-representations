#!/bin/bash
# Regenerate the corrected Kodak image-overfitting comparison after the audit
# fixes: paper/official layer depths, full-batch image fitting, and Muon only
# on hidden-layer weights with input/output weights and biases handled by Adam.
# This resumes the beta-0.9 artifact tree, skips completed images, and shards
# long sweeps so each GPU job stays under the observed 1-hour wall clock.
set -e
cd /home/user

CORE_ROOT="checkpoints/core_fullbatch_beta09"
DEFAULT_IMAGE_IDS="kodim01 kodim02 kodim03 kodim04 kodim05 kodim06 kodim07 kodim08 kodim09 kodim10 kodim11 kodim12 kodim13 kodim14 kodim15 kodim16 kodim17 kodim18 kodim19 kodim20 kodim21 kodim22 kodim23 kodim24"
IMAGE_IDS="${IMAGE_IDS:-$DEFAULT_IMAGE_IDS}"
MAX_IMAGES_PER_RUN="${MAX_IMAGES_PER_RUN:-4}"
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
    local final_checkpoint="$CORE_ROOT/$image_id/${arch}_${optimizer}_final.pt"

    if [ -f "$record" ] && [ -f "$final_checkpoint" ]; then
        echo "=== Skipping $arch + $optimizer on $image_id; completed record and final checkpoint already exist ==="
        return
    fi
    if [ -f "$record" ] && [ ! -f "$final_checkpoint" ]; then
        echo "=== Re-running $arch + $optimizer on $image_id; previous record was incomplete ==="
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

image_complete() {
    local image_id="$1"
    local method_name
    for method_name in relu_mlp_adam relu_mlp_muon relu_ffn_adam; do
        if [ ! -f "$CORE_ROOT/$image_id/${method_name}_record.json" ]; then
            return 1
        fi
        if [ ! -f "$CORE_ROOT/$image_id/${method_name}_final.pt" ]; then
            return 1
        fi
    done
    return 0
}

evaluate_progress() {
    echo "=== Evaluating current beta-0.9 Kodak artifacts ==="
    bash scripts/evaluate.sh "$CORE_ROOT" scoring/scores.json
}

remaining_images() {
    local image_id
    local missing=()
    for image_id in $IMAGE_IDS; do
        if ! image_complete "$image_id"; then
            missing+=("$image_id")
        fi
    done
    echo "${missing[*]}"
}

processed_images=0
for image_id in $IMAGE_IDS; do
    if image_complete "$image_id"; then
        echo "=== Skipping $image_id; all three records already exist ==="
        continue
    fi

    if [ "$MAX_IMAGES_PER_RUN" -gt 0 ] && [ "$processed_images" -ge "$MAX_IMAGES_PER_RUN" ]; then
        echo "=== Reached MAX_IMAGES_PER_RUN=$MAX_IMAGES_PER_RUN; stopping this shard early ==="
        break
    fi

    train_if_missing "$image_id" relu_mlp adam
    train_if_missing "$image_id" relu_mlp muon
    train_if_missing "$image_id" relu_ffn adam
    processed_images=$((processed_images + 1))
    evaluate_progress
done

remaining="$(remaining_images)"
if [ -n "$remaining" ]; then
    echo "=== Remaining incomplete images: $remaining ==="
else
    echo "=== All requested images are complete ==="
fi

evaluate_progress

echo "=== Validating workspace ==="
python3 validate.py --compare
