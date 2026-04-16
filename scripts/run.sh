#!/bin/bash
# Full training: all 12 configs × 5 Kodak images × 5000 epochs
# LRs: validated empirically for relu_mlp+Muon, paper Table 7 for rest.
set -e
cd /home/user

IMAGES="kodim01 kodim02 kodim03 kodim04 kodim05"
EPOCHS=5000

echo "=== Full Training Run (v3: best known LRs) ==="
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

    # ReLU MLP + Adam: LR=0.003 (paper)
    run_config $IMG relu_mlp adam "LR=0.003" --lr 0.003
    # ReLU MLP + Muon: aux=0.003, lr=0.02 (validated: 30.20 PSNR)
    run_config $IMG relu_mlp muon "Aux=0.003,MLR=0.02" --aux_lr 0.003 --muon_lr 0.02

    # ReLU FFN + Adam: LR=0.003 (Table 7)
    run_config $IMG relu_ffn adam "LR=0.003" --lr 0.003
    # ReLU FFN + Muon: aux=0.01, lr=0.1 (Table 7)
    run_config $IMG relu_ffn muon "Aux=0.01,MLR=0.1" --aux_lr 0.01 --muon_lr 0.1

    # Gaussian MLP + Adam: LR=0.003 (Table 7)
    run_config $IMG gaussian_mlp adam "LR=0.003" --lr 0.003
    # Gaussian MLP + Muon: aux=0.003, lr=0.01 (Table 7)
    run_config $IMG gaussian_mlp muon "Aux=0.003,MLR=0.01" --aux_lr 0.003 --muon_lr 0.01

    # Gaussian FFN + Adam: LR=0.01 (Table 7)
    run_config $IMG gaussian_ffn adam "LR=0.01" --lr 0.01
    # Gaussian FFN + Muon: aux=0.001, lr=0.01 (Table 7)
    run_config $IMG gaussian_ffn muon "Aux=0.001,MLR=0.01" --aux_lr 0.001 --muon_lr 0.01

    # SIREN + Adam: LR=0.001 (Table 7)
    run_config $IMG siren adam "LR=0.001" --lr 0.001
    # SIREN + Muon: aux=0.001, lr=0.003 (Table 7)
    run_config $IMG siren muon "Aux=0.001,MLR=0.003" --aux_lr 0.001 --muon_lr 0.003

    # WIRE + Adam: LR=0.01 (Table 7)
    run_config $IMG wire adam "LR=0.01" --lr 0.01
    # WIRE + Muon: aux=0.0003, lr=0.01 (Table 7)
    run_config $IMG wire muon "Aux=0.0003,MLR=0.01" --aux_lr 0.0003 --muon_lr 0.01

    # FINER + Adam: LR=0.0003 (Table 7), bias=1/sqrt(2)
    run_config $IMG finer adam "LR=0.0003" --lr 0.0003
    # FINER + Muon: aux=0.003, lr=0.001 (Table 7), bias=1/sqrt(2)
    run_config $IMG finer muon "Aux=0.003,MLR=0.001" --aux_lr 0.003 --muon_lr 0.001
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
