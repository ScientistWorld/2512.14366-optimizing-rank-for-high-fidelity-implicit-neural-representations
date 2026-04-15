#!/bin/bash
# Phase 1 completion: train remaining archs on kodim01 with FIXED activations.
# Fixed: Gaussian (a=5.0), FINER (data-dependent omega), SIREN (first layer init).
# Skips configs that already have _final.pt (completed in previous jobs).
set -e
cd /home/user

echo "=== Phase 1 Completion: Fixed activations, remaining configs on kodim01 ==="
echo "Start: $(date)"

mkdir -p checkpoints
EPOCHS=5000
IMAGE="data/kodak/kodim01.png"

train_model() {
    local arch=$1 optimizer=$2 lr=$3 aux_lr=$4 muon_lr=$5 extra="${@:6}"
    local tag="${arch}_${optimizer}"
    local outdir="checkpoints"

    # Skip if already completed (has _final.pt)
    if [[ -f "${outdir}/${tag}_final.pt" ]]; then
        echo "SKIP: ${tag} already completed"
        return 0
    fi

    echo "=== Training: ${tag} ==="
    if [[ "$optimizer" == "muon" ]]; then
        python3 -m method.train --image "$IMAGE" --arch "$arch" --optimizer muon \
            --epochs $EPOCHS --muon_lr "$muon_lr" --aux_lr "$aux_lr" \
            --batch_size 4096 --eval_every 1000 --no_lpips \
            --output_dir "$outdir" --seed 42 $extra
    else
        python3 -m method.train --image "$IMAGE" --arch "$arch" --optimizer adam \
            --epochs $EPOCHS --lr "$lr" --batch_size 4096 \
            --eval_every 1000 --no_lpips --output_dir "$outdir" --seed 42 $extra
    fi
    echo "=== Done: ${tag} ==="
}

# Evaluate existing checkpoints first (quick, gets us scores even if job is killed)
echo "=== Evaluating existing checkpoints ==="
python3 -m eval.evaluate --checkpoint_dir checkpoints --output scoring/scores.json --device cuda || echo "Eval had errors, continuing..."

echo ""
echo "=== Training remaining configs (Adam configs first for reliability) ==="

# Gaussian MLP: Adam LR=0.003, a=5.0
train_model gaussian_mlp adam 0.003 "" "" --gauss_a 5.0

# Gaussian FFN: Adam LR=0.01, a=1.0
train_model gaussian_ffn adam 0.01 "" "" --gauss_a 1.0 --hidden_dim 256

# SIREN: Adam LR=0.001
train_model siren adam 0.001 "" ""

# WIRE: Adam LR=0.01
train_model wire adam 0.01 "" ""

# FINER: Adam LR=0.0003
train_model finer adam 0.0003 "" ""

# ReLU FFN Muon: retrain (partial checkpoint removed)
train_model relu_ffn muon "" 0.01 0.02 --hidden_dim 256

# Gaussian MLP: Muon Aux=0.003, LR=0.01, a=5.0
train_model gaussian_mlp muon "" 0.003 0.01 --gauss_a 5.0

# Gaussian FFN: Muon Aux=0.001, LR=0.01, a=1.0
train_model gaussian_ffn muon "" 0.001 0.01 --gauss_a 1.0 --hidden_dim 256

# SIREN: Muon Aux=0.001, LR=0.003
train_model siren muon "" 0.001 0.003

# WIRE: Muon Aux=0.0003, LR=0.01
train_model wire muon "" 0.0003 0.01

# FINER: Muon Aux=0.003, LR=0.001
train_model finer muon "" 0.003 0.001

echo ""
echo "=== Final evaluation ==="
python3 -m eval.evaluate --checkpoint_dir checkpoints --output scoring/scores.json --device cuda

echo "=== All done ==="
echo "End: $(date)"
