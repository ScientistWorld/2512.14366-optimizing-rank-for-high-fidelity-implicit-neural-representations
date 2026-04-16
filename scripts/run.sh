#!/bin/bash
# Full training: all 12 configs × 5 Kodak images × 5000 epochs
# Paper Table 7 hyperparameters, full-batch training.
# Fixes: SIREN omega in forward, FINER init, Gaussian init, Muon LRs.
set -e
cd /home/user

IMAGES="kodim01 kodim02 kodim03 kodim04 kodim05"
EPOCHS=5000

echo "=== Full Training Run (Fixed) ==="
echo "Configs: 12 (6 arch × 2 optimizers)"
echo "Images: 5 Kodak images"
echo "Epochs: $EPOCHS"
echo "Start: $(date)"

run_config() {
    local img=$1 arch=$2 opt=$3 extra_name=$4
    shift 4
    echo ""
    echo "--- $img $arch $opt ($extra_name) ---"
    echo "Start: $(date)"
    python3 -m method.train \
        --image data/kodak/${img}.png \
        --arch $arch --optimizer $opt \
        "$@" \
        --epochs $EPOCHS --batch_size 0 \
        --eval_every 500 --no_lpips \
        --output_dir checkpoints/${img} --seed 42
    echo "Done: $(date)"
}

for IMG in $IMAGES; do
    echo ""
    echo "=== Image: $IMG ==="

    # ReLU MLP + Adam: LR=0.003
    run_config $IMG relu_mlp adam "LR=0.003" --lr 0.003
    # ReLU MLP + Muon: Aux=0.003, Muon LR=0.02 (lowered from 0.1 for stability)
    run_config $IMG relu_mlp muon "Aux=0.003,MLR=0.02" --aux_lr 0.003 --muon_lr 0.02

    # ReLU FFN + Adam: LR=0.001
    run_config $IMG relu_ffn adam "LR=0.001" --lr 0.001
    # ReLU FFN + Muon: Aux=0.001, Muon LR=0.003
    run_config $IMG relu_ffn muon "Aux=0.001,MLR=0.003" --aux_lr 0.001 --muon_lr 0.003

    # Gaussian MLP + Adam: LR=0.0003 (lower for narrow Gaussian init)
    run_config $IMG gaussian_mlp adam "LR=0.0003" --lr 0.0003
    # Gaussian MLP + Muon: Aux=0.0003, Muon LR=0.02
    run_config $IMG gaussian_mlp muon "Aux=0.0003,MLR=0.02" --aux_lr 0.0003 --muon_lr 0.02

    # Gaussian FFN + Adam: LR=0.0003 (lower for narrow Gaussian init)
    run_config $IMG gaussian_ffn adam "LR=0.0003" --lr 0.0003
    # Gaussian FFN + Muon: Aux=0.0003, Muon LR=0.003
    run_config $IMG gaussian_ffn muon "Aux=0.0003,MLR=0.003" --aux_lr 0.0003 --muon_lr 0.003

    # SIREN + Adam: LR=0.001
    run_config $IMG siren adam "LR=0.001" --lr 0.001
    # SIREN + Muon: Aux=0.001, Muon LR=0.003
    run_config $IMG siren muon "Aux=0.001,MLR=0.003" --aux_lr 0.001 --muon_lr 0.003

    # WIRE + Adam: LR=0.001
    run_config $IMG wire adam "LR=0.001" --lr 0.001
    # WIRE + Muon: Aux=0.001, Muon LR=0.003
    run_config $IMG wire muon "Aux=0.001,MLR=0.003" --aux_lr 0.001 --muon_lr 0.003

    # FINER + Adam: LR=0.001
    run_config $IMG finer adam "LR=0.001" --lr 0.001
    # FINER + Muon: Aux=0.001, Muon LR=0.003
    run_config $IMG finer muon "Aux=0.001,MLR=0.003" --aux_lr 0.001 --muon_lr 0.003
done

echo ""
echo "=== Training complete. Running evaluation... ==="
echo "Eval start: $(date)"

python3 eval/evaluate.py \
    --checkpoint_dir checkpoints \
    --data_dir data/kodak \
    --output scoring/scores.json

echo "=== Evaluation complete ==="
echo "End: $(date)"
