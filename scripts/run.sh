#!/bin/bash
# GPU job: Test Muon INR with 500 epochs each - quick validation before full run.
# Tests core claim: ReLU MLP + Muon vs Adam.
set -e

cd /home/user

echo "=== GPU: Muon INR Quick Test ==="
echo "Start: $(date)"

# Core claim configs only (4 runs, 500 epochs each = ~30 min total)
configs=(
    "relu_mlp:adam:0.003"
    "relu_mlp:muon:0.02:0.003"
    "relu_ffn:adam:0.003"
    "relu_ffn:muon:0.02:0.003"
)

for cfg in "${configs[@]}"; do
    IFS=':' read -ra P <<< "$cfg"
    arch="${P[0]}"
    opt="${P[1]}"
    lr="${P[2]}"
    # For Muon: P[2]=muon_lr, P[3]=aux_lr
    muon_lr="${P[2]:-}"
    aux_lr="${P[3]:-}"

    echo ""
    echo "=== Training $arch + $opt (500 epochs) ==="
    echo "Time: $(date)"

    base=(
        --image data/kodak/kodim01.png
        --arch "$arch"
        --optimizer "$opt"
        --epochs 500
        --batch_size 8192
        --eval_every 100
        --output_dir checkpoints
        --device cuda
        --seed 42
        --hidden_dim 300
        --num_layers 5
    )

    if [ "$opt" = "adam" ]; then
        if [ "$arch" = "relu_ffn" ]; then
            python3 -m method.train "${base[@]}" --lr "$lr" --num_frequencies 256 --hidden_dim 256 --no_lpips
        else
            python3 -m method.train "${base[@]}" --lr "$lr" --no_lpips
        fi
    else
        if [ "$arch" = "relu_ffn" ]; then
            python3 -m method.train "${base[@]}" --muon_lr "$muon_lr" --aux_lr "$aux_lr" --num_frequencies 256 --hidden_dim 256 --no_lpips
        else
            python3 -m method.train "${base[@]}" --muon_lr "$muon_lr" --aux_lr "$aux_lr" --no_lpips
        fi
    fi

    echo "=== Done: $arch + $opt ==="
done

echo ""
echo "Training complete. Evaluating on all 24 Kodak images..."
echo "Eval start: $(date)"

bash scripts/evaluate.sh

echo ""
echo "=== Done ==="
echo "End: $(date)"