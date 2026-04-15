#!/bin/bash
# GPU job: Comprehensive image overfitting experiment.
# Runs all 7 architectures × 2 optimizers on kodim01 with 5000 epochs,
# using the paper's best learning rates from Table 7.
# Then runs key configs on 5 additional Kodak images.
set -e
cd /home/user

echo "=== Comprehensive INR Image Overfitting ==="
echo "Start: $(date)"

mkdir -p checkpoints

# Paper's best LRs from Table 7 (selected by lowest LPIPS on kodim01)
EPOCHS=5000

train_model() {
    local arch=$1 optimizer=$2 image=$3 lr=$4 aux_lr=$5 muon_lr=$6 outdir=$7
    local extra_args=""

    # FFN models use 4-layer MLP with 256 hidden dim; others use 5-layer with 300
    if [[ "$arch" == *"ffn"* ]]; then
        extra_args="--hidden_dim 256"
    else
        extra_args="--hidden_dim 300 --num_layers 5"
    fi

    if [[ "$optimizer" == "muon" ]]; then
        python3 -m method.train \
            --image "$image" \
            --arch "$arch" \
            --optimizer muon \
            --epochs $EPOCHS \
            --muon_lr "$muon_lr" \
            --aux_lr "$aux_lr" \
            $extra_args \
            --batch_size 4096 \
            --eval_every 1000 \
            --no_lpips \
            --output_dir "$outdir" \
            --seed 42
    else
        python3 -m method.train \
            --image "$image" \
            --arch "$arch" \
            --optimizer adam \
            --epochs $EPOCHS \
            --lr "$lr" \
            $extra_args \
            --batch_size 4096 \
            --eval_every 1000 \
            --no_lpips \
            --output_dir "$outdir" \
            --seed 42
    fi
}

echo "=== Phase 1: All 7 archs × 2 optimizers on kodim01 ($EPOCHS epochs) ==="
echo "Paper Table 7 best LRs"
echo ""

# ReLU MLP: Adam LR=0.003, Muon Aux=0.003, Muon LR=0.1
echo "--- relu_mlp + Adam ---"
train_model relu_mlp adam "data/kodak/kodim01.png" 0.003 "" "" checkpoints
echo "--- relu_mlp + Muon ---"
train_model relu_mlp muon "data/kodak/kodim01.png" "" 0.003 0.1 checkpoints

# ReLU FFN: Adam LR=0.003, Muon Aux=0.01, Muon LR=0.1
echo "--- relu_ffn + Adam ---"
train_model relu_ffn adam "data/kodak/kodim01.png" 0.003 "" "" checkpoints
echo "--- relu_ffn + Muon ---"
train_model relu_ffn muon "data/kodak/kodim01.png" "" 0.01 0.1 checkpoints

# Gaussian MLP: Adam LR=0.003, Muon Aux=0.003, Muon LR=0.01
echo "--- gaussian_mlp + Adam ---"
train_model gaussian_mlp adam "data/kodak/kodim01.png" 0.003 "" "" checkpoints
echo "--- gaussian_mlp + Muon ---"
train_model gaussian_mlp muon "data/kodak/kodim01.png" "" 0.003 0.01 checkpoints

# Gaussian FFN: Adam LR=0.01, Muon Aux=0.001, Muon LR=0.01
echo "--- gaussian_ffn + Adam ---"
train_model gaussian_ffn adam "data/kodak/kodim01.png" 0.01 "" "" checkpoints
echo "--- gaussian_ffn + Muon ---"
train_model gaussian_ffn muon "data/kodak/kodim01.png" "" 0.001 0.01 checkpoints

# SIREN: Adam LR=0.001, Muon Aux=0.001, Muon LR=0.003
echo "--- siren + Adam ---"
train_model siren adam "data/kodak/kodim01.png" 0.001 "" "" checkpoints
echo "--- siren + Muon ---"
train_model siren muon "data/kodak/kodim01.png" "" 0.001 0.003 checkpoints

# WIRE (real): Adam LR=0.01, Muon Aux=0.0003, Muon LR=0.01
echo "--- wire + Adam ---"
train_model wire adam "data/kodak/kodim01.png" 0.01 "" "" checkpoints
echo "--- wire + Muon ---"
train_model wire muon "data/kodak/kodim01.png" "" 0.0003 0.01 checkpoints

# FINER: Adam LR=0.0003, Muon Aux=0.003, Muon LR=0.001
echo "--- finer + Adam ---"
train_model finer adam "data/kodak/kodim01.png" 0.0003 "" "" checkpoints
echo "--- finer + Muon ---"
train_model finer muon "data/kodak/kodim01.png" "" 0.003 0.001 checkpoints

echo ""
echo "=== Phase 2: Key configs on 5 more Kodak images ==="
for img_num in 05 10 15 20 23; do
    IMAGE="data/kodak/kodim${img_num}.png"
    OUTDIR="checkpoints/kodim${img_num}"
    mkdir -p "$OUTDIR"
    for arch in relu_mlp relu_ffn gaussian_mlp siren; do
        case $arch in
            relu_mlp)   alr=0.003; aux=0.003; mlr=0.1 ;;
            relu_ffn)   alr=0.003; aux=0.01;  mlr=0.1 ;;
            gaussian_mlp) alr=0.003; aux=0.003; mlr=0.01 ;;
            siren)      alr=0.001; aux=0.001; mlr=0.003 ;;
        esac

        echo "--- kodim${img_num}: $arch + Adam ---"
        train_model "$arch" adam "$IMAGE" "$alr" "" "" "$OUTDIR"
        echo "--- kodim${img_num}: $arch + Muon ---"
        train_model "$arch" muon "$IMAGE" "" "$aux" "$mlr" "$OUTDIR"
    done
done

echo ""
echo "=== Phase 3: Evaluate all checkpoints ==="
python3 -m eval.evaluate \
    --checkpoint_dir checkpoints \
    --output scoring/scores.json \
    --device cuda

echo ""
echo "=== Done ==="
echo "End: $(date)"
