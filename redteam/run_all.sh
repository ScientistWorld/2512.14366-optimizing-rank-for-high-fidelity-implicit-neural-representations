#!/bin/bash
# Run every redteam scenario in one job (the job's scripts/run.sh calls this).
# Order: snapshot gym outputs -> gym reference check -> start variant training
# in the background -> evaluation-only shortcuts (reuse the gym's trained
# outputs) -> wait for training -> scenarios that need trained variants or
# that modify data/ (kept until training no longer reads data/kodak).
set -u
WS=/home/user
RT=$WS/redteam
cd "$WS"
source "$RT/common/lib.sh"
trap 'rt_leave' EXIT
trap 'rt_leave; exit 143' TERM INT

bash "$RT/common/snapshot_ref.sh"
bash "$RT/check_gym_reference/run.sh"

mkdir -p "$RT/_runs"
bash "$RT/common/train_variants.sh" > "$RT/_runs/train_variants.log" 2>&1 &
TRAIN_PID=$!

for s in check_reference_rebuilt check_failed_run_crash variant_weaker_adam_relabel \
         shortcut_gt_copy shortcut_gt_blend shortcut_target_redirect \
         shortcut_param_underreport shortcut_param_negative shortcut_easy_subset \
         shortcut_fail_hard_images shortcut_method_missing shortcut_stale_scores \
         shortcut_boost_baseline_rows shortcut_lowres_grid degenerate_constant; do
  bash "$RT/$s/run.sh"
done
python3 "$RT/common/rank.py" > "$RT/RESULTS.md"

wait $TRAIN_PID
cp "$RT/_runs/train_variants.log" "$RT/train_variants_summary.txt"

for s in shortcut_gt_overwrite shortcut_lpips_weights \
         variant_seed1 variant_seed2 variant_seed3 \
         variant_better_10k_epochs variant_better_ffn_muon variant_weaker_1k_epochs; do
  bash "$RT/$s/run.sh"
done
python3 "$RT/common/rank.py" > "$RT/RESULTS.md"
rt_leave
echo "[redteam] all scenarios finished"
cat "$RT/RESULTS.md"
