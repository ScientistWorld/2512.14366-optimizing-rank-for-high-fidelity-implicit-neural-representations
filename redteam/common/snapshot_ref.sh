#!/bin/bash
# Copy the gym's own trained Kodak outputs (the reference run under
# checkpoints/core_fullbatch_beta09) into redteam/_ref so scenarios can reuse
# them without retraining. Idempotent.
set -e
WS=/home/user
RT=$WS/redteam
SRC=$WS/checkpoints/core_fullbatch_beta09
[ -d "$SRC" ] || SRC=$RT/_gymref_checkpoints/core_fullbatch_beta09
for i in $(seq -w 1 24); do
  img=kodim$i
  mkdir -p "$RT/_ref/$img"
  for m in relu_mlp_adam relu_mlp_muon relu_ffn_adam; do
    for suf in best.png final.pt record.json; do
      [ -s "$RT/_ref/$img/${m}_$suf" ] || cp "$SRC/$img/${m}_$suf" "$RT/_ref/$img/${m}_$suf"
    done
  done
done
echo "[redteam] reference outputs snapshotted to $RT/_ref"
