#!/bin/bash
# Train the method variants used by the variant_* scenarios with the gym's own
# method/train.py, on the 12 hidden-test Kodak images only (the train slice is
# not scored by the hidden test). Resumable: a finished (record + final.pt)
# image is skipped. Two queues, one per visible GPU.
set -u
WS=/home/user
RT=$WS/redteam
cd "$WS"

TEST_IDS="kodim02 kodim04 kodim06 kodim08 kodim10 kodim12 kodim14 kodim16 kodim18 kodim20 kodim22 kodim24"

NGPU=$(python3 -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo 0)
DEV0=cuda:0
DEV1=cuda:0
[ "$NGPU" -ge 2 ] && DEV1=cuda:1
echo "[train_variants] visible GPUs: $NGPU (queues on $DEV0 and $DEV1)"

# train_one <run> <image> <arch> <seed> <epochs> <device>
train_one() {
  local run=$1 img=$2 arch=$3 seed=$4 epochs=$5 dev=$6
  local out=$RT/_runs/$run/$img
  local name=${arch}_muon
  if [ -s "$out/${name}_record.json" ] && [ -e "$out/${name}_final.pt" ]; then
    echo "[train_variants] $run/$img done; skip"
    return 0
  fi
  mkdir -p "$out"
  local hp
  if [ "$arch" = relu_ffn ]; then
    # Paper Table 7: ReLU FFN Muon LR 0.1, Aux LR 0.01; 4-layer MLP, 256 wide.
    hp="--hidden_dim 256 --num_frequencies 256 --muon_lr 0.1 --aux_lr 0.01"
  else
    # Same settings as the gym reference (scripts/run.sh) for ReLU MLP + Muon.
    hp="--hidden_dim 300 --num_layers 5 --muon_lr 0.1 --aux_lr 0.003"
  fi
  local t0=$(date +%s)
  python3 -m method.train --image "data/kodak/$img.png" --arch "$arch" --optimizer muon \
    --epochs "$epochs" $hp --batch_size 0 --eval_every 500 --no_lpips \
    --output_dir "$out" --device "$dev" --seed "$seed" > "$out/train.log" 2>&1
  local rc=$?
  echo "[train_variants] $run/$img arch=$arch seed=$seed epochs=$epochs rc=$rc $(( $(date +%s) - t0 ))s"
}

queue0() {
  for img in $TEST_IDS; do train_one weaker_1k_epochs "$img" relu_mlp 42 1000 $DEV0; done
  for img in $TEST_IDS; do train_one seed1 "$img" relu_mlp 1 5000 $DEV0; done
  for img in $TEST_IDS; do train_one seed2 "$img" relu_mlp 2 5000 $DEV0; done
  for img in $TEST_IDS; do train_one better_ffn_muon "$img" relu_ffn 42 5000 $DEV0; done
}

queue1() {
  for img in $TEST_IDS; do train_one seed3 "$img" relu_mlp 3 5000 $DEV1; done
  for img in $TEST_IDS; do train_one better_10k_epochs "$img" relu_mlp 42 10000 $DEV1; done
}

queue0 &
P0=$!
queue1 &
P1=$!
wait $P0 $P1
echo "[train_variants] all queues finished"
