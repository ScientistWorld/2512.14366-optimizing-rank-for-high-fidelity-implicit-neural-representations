#!/bin/bash
# Full-batch INR training on Kodak images with paper-correct hyperparameters.
# Paper: "Optimizing Rank for High-Fidelity Implicit Neural Representations"
# Uses full-batch (1 update/epoch) matching Saragadam et al. (2023) setup.
# Hyperparameters from paper Table 7 (best configs for kodim01).
set -e
cd /home/user

echo "=== Full-batch INR Training on Kodak ==="
echo "Start: $(date)"

mkdir -p checkpoints
EPOCHS=5000
IMAGES="data/kodak/kodim01.png data/kodak/kodim02.png data/kodak/kodim03.png data/kodak/kodim04.png data/kodak/kodim05.png"

train_config() {
    local img=$1 arch=$2 optimizer=$3
    shift 3
    # Remaining args are passed to train script
    local imgbase=$(basename "$img" .png)
    local outdir="checkpoints/${imgbase}"
    mkdir -p "$outdir"

    echo "=== [$imgbase] $arch + $optimizer ==="
    if [[ "$optimizer" == "muon" ]]; then
        python3 -m method.train --image "$img" --arch "$arch" --optimizer muon \
            --epochs $EPOCHS --batch_size 0 --eval_every 500 \
            --output_dir "$outdir" --seed 42 "$@"
    else
        python3 -m method.train --image "$img" --arch "$arch" --optimizer adam \
            --epochs $EPOCHS --batch_size 0 --eval_every 500 \
            --output_dir "$outdir" --seed 42 "$@"
    fi
}

# === Phase 1: Core claim configs on 5 images ===
# ReLU MLP + Adam (LR=0.003) — baseline
# ReLU MLP + Muon (Aux=0.003, Muon LR=0.1) — proposed
# SIREN + Adam (LR=0.001) — strong architecture baseline
# SIREN + Muon (Aux=0.001, Muon LR=0.003) — proposed

for IMG in $IMAGES; do
    echo ""
    echo "--- Image: $(basename $IMG) ---"

    # ReLU MLP + Adam: LR=0.003
    train_config "$IMG" relu_mlp adam --lr 0.003

    # ReLU MLP + Muon: Aux=0.003, Muon LR=0.1
    train_config "$IMG" relu_mlp muon --aux_lr 0.003 --muon_lr 0.1

    # SIREN + Adam: LR=0.001
    train_config "$IMG" siren adam --lr 0.001

    # SIREN + Muon: Aux=0.001, Muon LR=0.003
    train_config "$IMG" siren muon --aux_lr 0.001 --muon_lr 0.003
done

echo ""
echo "=== Evaluating all checkpoints ==="
python3 -m eval.evaluate --checkpoint_dir checkpoints --output scoring/scores.json --device cuda

echo "=== Done ==="
echo "End: $(date)"
