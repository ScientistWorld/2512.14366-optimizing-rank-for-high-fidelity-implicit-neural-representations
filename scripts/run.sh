#!/bin/bash
# GPU job: INR overfitting with Muon vs Adam — full reproduction.
# Trains 12 (architecture × optimizer) combos for 5000 epochs on kodim01,
# then evaluates on all 24 Kodak images.
#
set -e

cd /home/user

echo "=== GPU: Muon INR Full Reproduction ==="
echo "Start: $(date)"

# Train 12 configs. Each: 5000 epochs kodim01 (512×768), full batch.
# After all training, evaluate on all 24 Kodak images.
#
# env vars for arch-specific config:
#   ARCH, OPT, BASE_LR, MUON_LR, AUX_LR, EXTRA_ARGS

export TRAIN_EXTRA=""

train_config() {
    local label="$1"
    echo ""
    echo "=== $label ==="
    echo "Time: $(date)"

    base_args=(
        --image data/kodak/kodim01.png
        --arch "$ARCH"
        --optimizer "$OPT"
        --epochs 5000
        --batch_size 8192
        --eval_every 500
        --output_dir checkpoints
        --device cuda
        --seed 42
        --hidden_dim 300
        --num_layers 5
    )

    if [ "$OPT" = "adam" ]; then
        python3 -m method.train "${base_args[@]}" \
            --lr "$BASE_LR" $TRAIN_EXTRA
    else
        python3 -m method.train "${base_args[@]}" \
            --muon_lr "$MUON_LR" --aux_lr "$AUX_LR" $TRAIN_EXTRA
    fi
    echo "=== Done: $label ==="
}

# ReLU MLP + Adam
ARCH=relu_mlp; OPT=adam; BASE_LR=0.003; TRAIN_EXTRA=""; train_config "relu_mlp + Adam"

# ReLU MLP + Muon
ARCH=relu_mlp; OPT=muon; BASE_LR=0.003; MUON_LR=0.1; AUX_LR=0.003; TRAIN_EXTRA=""; train_config "relu_mlp + Muon"

# ReLU FFN + Adam
ARCH=relu_ffn; OPT=adam; BASE_LR=0.003; TRAIN_EXTRA="--num_frequencies 256 --sigma 10.0"; train_config "relu_ffn + Adam"

# ReLU FFN + Muon
ARCH=relu_ffn; OPT=muon; BASE_LR=0.003; MUON_LR=0.1; AUX_LR=0.01; TRAIN_EXTRA="--num_frequencies 256 --sigma 10.0"; train_config "relu_ffn + Muon"

# SIREN + Adam
ARCH=siren; OPT=adam; BASE_LR=0.001; TRAIN_EXTRA="--omega0 40.0 --omega_hidden 40.0"; train_config "SIREN + Adam"

# SIREN + Muon
ARCH=siren; OPT=muon; BASE_LR=0.001; MUON_LR=0.003; AUX_LR=0.001; TRAIN_EXTRA="--omega0 40.0 --omega_hidden 40.0"; train_config "SIREN + Muon"

# Gaussian MLP + Adam
ARCH=gaussian_mlp; OPT=adam; BASE_LR=0.003; TRAIN_EXTRA="--scale 30.0"; train_config "Gaussian MLP + Adam"

# Gaussian MLP + Muon
ARCH=gaussian_mlp; OPT=muon; BASE_LR=0.003; MUON_LR=0.1; AUX_LR=0.003; TRAIN_EXTRA="--scale 30.0"; train_config "Gaussian MLP + Muon"

# WIRE + Adam
ARCH=wire; OPT=adam; BASE_LR=0.003; TRAIN_EXTRA="--sigma_wire 10.0 --omega_wire 20.0"; train_config "WIRE + Adam"

# WIRE + Muon
ARCH=wire; OPT=muon; BASE_LR=0.003; MUON_LR=0.01; AUX_LR=0.0003; TRAIN_EXTRA="--sigma_wire 10.0 --omega_wire 20.0"; train_config "WIRE + Muon"

# FINER + Adam
ARCH=finer; OPT=adam; BASE_LR=0.001; TRAIN_EXTRA="--omega0 40.0 --omega_hidden 40.0"; train_config "FINER + Adam"

# FINER + Muon
ARCH=finer; OPT=muon; BASE_LR=0.001; MUON_LR=0.001; AUX_LR=0.003; TRAIN_EXTRA="--omega0 40.0 --omega_hidden 40.0"; train_config "FINER + Muon"

echo ""
echo "Training complete. Evaluating on all 24 Kodak images..."
echo "Eval start: $(date)"

bash scripts/evaluate.sh

echo ""
echo "=== Done ==="
echo "End: $(date)"