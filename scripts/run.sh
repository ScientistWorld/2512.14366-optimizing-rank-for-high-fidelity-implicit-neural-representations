#!/bin/bash
# Continue: kodim04 remainder, kodim05 all
set -e
cd /home/user

EPOCHS=5000

echo "=== Evaluating existing checkpoints first ==="
python3 eval/evaluate.py \
    --checkpoint_dir checkpoints \
    --data_dir data/kodak \
    --output scoring/scores.json

echo "=== Continuing Training ==="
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

# Finish kodim04
echo "=== Finishing kodim04 ==="
run_config kodim04 gaussian_mlp muon "Aux=0.003,MLR=0.01" --aux_lr 0.003 --muon_lr 0.01
run_config kodim04 gaussian_ffn adam "LR=0.01" --lr 0.01
run_config kodim04 gaussian_ffn muon "Aux=0.001,MLR=0.01" --aux_lr 0.001 --muon_lr 0.01
run_config kodim04 siren adam "LR=0.001" --lr 0.001
run_config kodim04 siren muon "Aux=0.001,MLR=0.003" --aux_lr 0.001 --muon_lr 0.003
run_config kodim04 wire adam "LR=0.01" --lr 0.01
run_config kodim04 wire muon "Aux=0.0003,MLR=0.01" --aux_lr 0.0003 --muon_lr 0.01
run_config kodim04 finer adam "LR=0.0003" --lr 0.0003
run_config kodim04 finer muon "Aux=0.003,MLR=0.001" --aux_lr 0.003 --muon_lr 0.001

# Full kodim05
for IMG in kodim05; do
    echo ""
    echo "=== Image: $IMG ==="
    run_config $IMG relu_mlp adam "LR=0.003" --lr 0.003
    run_config $IMG relu_mlp muon "Aux=0.003,MLR=0.02" --aux_lr 0.003 --muon_lr 0.02
    run_config $IMG relu_ffn adam "LR=0.003" --lr 0.003
    run_config $IMG relu_ffn muon "Aux=0.01,MLR=0.1" --aux_lr 0.01 --muon_lr 0.1
    run_config $IMG gaussian_mlp adam "LR=0.003" --lr 0.003
    run_config $IMG gaussian_mlp muon "Aux=0.003,MLR=0.01" --aux_lr 0.003 --muon_lr 0.01
    run_config $IMG gaussian_ffn adam "LR=0.01" --lr 0.01
    run_config $IMG gaussian_ffn muon "Aux=0.001,MLR=0.01" --aux_lr 0.001 --muon_lr 0.01
    run_config $IMG siren adam "LR=0.001" --lr 0.001
    run_config $IMG siren muon "Aux=0.001,MLR=0.003" --aux_lr 0.001 --muon_lr 0.003
    run_config $IMG wire adam "LR=0.01" --lr 0.01
    run_config $IMG wire muon "Aux=0.0003,MLR=0.01" --aux_lr 0.0003 --muon_lr 0.01
    run_config $IMG finer adam "LR=0.0003" --lr 0.0003
    run_config $IMG finer muon "Aux=0.003,MLR=0.001" --aux_lr 0.003 --muon_lr 0.001
done

echo ""
echo "=== Training complete. Running evaluation... ==="
python3 eval/evaluate.py \
    --checkpoint_dir checkpoints \
    --data_dir data/kodak \
    --output scoring/scores.json

echo "=== Evaluation complete ==="
echo "End: $(date)"
