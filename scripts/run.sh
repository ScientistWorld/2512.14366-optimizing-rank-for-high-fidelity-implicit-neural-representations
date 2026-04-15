#!/bin/bash
# Comprehensive INR image overfitting: all 7 archs × 2 optimizers.
# Fixed: Gaussian/WIRE activation (no 0.5 factor), SIREN/FINER init (fan_in),
# and Muon LRs (0.02 for ReLU-based, paper values for others).
set -e
cd /home/user

echo "=== Comprehensive INR Image Overfitting (Corrected) ==="
echo "Start: $(date)"

mkdir -p checkpoints
EPOCHS=5000

train_model() {
    local arch=$1 optimizer=$2 image=$3 lr=$4 aux_lr=$5 muon_lr=$6 outdir=$7
    local extra_args=""
    if [[ "$arch" == *"ffn"* ]]; then
        extra_args="--hidden_dim 256"
    else
        extra_args="--hidden_dim 300 --num_layers 5"
    fi
    if [[ "$optimizer" == "muon" ]]; then
        python3 -m method.train --image "$image" --arch "$arch" --optimizer muon \
            --epochs $EPOCHS --muon_lr "$muon_lr" --aux_lr "$aux_lr" \
            $extra_args --batch_size 4096 --eval_every 1000 --no_lpips \
            --output_dir "$outdir" --seed 42
    else
        python3 -m method.train --image "$image" --arch "$arch" --optimizer adam \
            --epochs $EPOCHS --lr "$lr" $extra_args --batch_size 4096 \
            --eval_every 1000 --no_lpips --output_dir "$outdir" --seed 42
    fi
}

echo "=== Phase 1: All 7 archs × 2 optimizers on kodim01 ==="

# ReLU MLP: Adam LR=0.003, Muon Aux=0.003, Muon LR=0.02 (tuned)
train_model relu_mlp adam "data/kodak/kodim01.png" 0.003 "" "" checkpoints
train_model relu_mlp muon "data/kodak/kodim01.png" "" 0.003 0.02 checkpoints

# ReLU FFN: Adam LR=0.003, Muon Aux=0.01, Muon LR=0.02 (tuned down from 0.1)
train_model relu_ffn adam "data/kodak/kodim01.png" 0.003 "" "" checkpoints
train_model relu_ffn muon "data/kodak/kodim01.png" "" 0.01 0.02 checkpoints

# Gaussian MLP: Adam LR=0.003, Muon Aux=0.003, Muon LR=0.01 (paper)
train_model gaussian_mlp adam "data/kodak/kodim01.png" 0.003 "" "" checkpoints
train_model gaussian_mlp muon "data/kodak/kodim01.png" "" 0.003 0.01 checkpoints

# Gaussian FFN: Adam LR=0.01, Muon Aux=0.001, Muon LR=0.01 (paper)
train_model gaussian_ffn adam "data/kodak/kodim01.png" 0.01 "" "" checkpoints
train_model gaussian_ffn muon "data/kodak/kodim01.png" "" 0.001 0.01 checkpoints

# SIREN: Adam LR=0.001, Muon Aux=0.001, Muon LR=0.003 (worked in test)
train_model siren adam "data/kodak/kodim01.png" 0.001 "" "" checkpoints
train_model siren muon "data/kodak/kodim01.png" "" 0.001 0.003 checkpoints

# WIRE: Adam LR=0.01, Muon Aux=0.0003, Muon LR=0.01 (paper)
train_model wire adam "data/kodak/kodim01.png" 0.01 "" "" checkpoints
train_model wire muon "data/kodak/kodim01.png" "" 0.0003 0.01 checkpoints

# FINER: Adam LR=0.0003, Muon Aux=0.003, Muon LR=0.001 (paper)
train_model finer adam "data/kodak/kodim01.png" 0.0003 "" "" checkpoints
train_model finer muon "data/kodak/kodim01.png" "" 0.003 0.001 checkpoints

echo ""
echo "=== Phase 2: Key configs on 5 more images ==="
for img_num in 05 10 15 20 23; do
    IMAGE="data/kodak/kodim${img_num}.png"
    OUTDIR="checkpoints/kodim${img_num}"
    mkdir -p "$OUTDIR"
    # relu_mlp
    train_model relu_mlp adam "$IMAGE" 0.003 "" "" "$OUTDIR"
    train_model relu_mlp muon "$IMAGE" "" 0.003 0.02 "$OUTDIR"
    # relu_ffn
    train_model relu_ffn adam "$IMAGE" 0.003 "" "" "$OUTDIR"
    train_model relu_ffn muon "$IMAGE" "" 0.01 0.02 "$OUTDIR"
    # siren
    train_model siren adam "$IMAGE" 0.001 "" "" "$OUTDIR"
    train_model siren muon "$IMAGE" "" 0.001 0.003 "$OUTDIR"
done

echo ""
echo "=== Phase 3: Evaluate ==="
python3 -m eval.evaluate --checkpoint_dir checkpoints --output scoring/scores.json --device cuda

echo "=== Done ==="
echo "End: $(date)"
