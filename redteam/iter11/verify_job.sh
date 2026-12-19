#!/bin/bash
# Iteration-11 final check: does the reference pipeline (redteam/iter11/run_reference.sh,
# identical to the restored scripts/run.sh) retrain the committed reference with the
# current method code? Retrains all four reference rows on one landscape image
# (kodim02) and one portrait image (kodim04) into a scratch directory, then compares
# weights and evaluator metrics with the committed reference fits. Results go to
# redteam/iter11/verify/.
set -u
cd /home/user
OUT=redteam/iter11/verify
CK=/home/user/tmp/verify_ckpt
mkdir -p "$OUT"
rm -rf "$CK"
mkdir -p "$CK"

NGPU=$(python3 -c "import torch; print(torch.cuda.device_count())")
D0=cuda:0; D1=cuda:0
[ "$NGPU" -ge 2 ] && D1=cuda:1
echo "[$(date +%T)] fitting on $D0/$D1"
CHECKPOINT_DIR=$CK IMAGE_IDS="kodim02" DEVICE=$D0 TRAIN_ONLY=1 \
  bash redteam/iter11/run_reference.sh > "$OUT/fit_kodim02.log" 2>&1 &
P0=$!
CHECKPOINT_DIR=$CK IMAGE_IDS="kodim04" DEVICE=$D1 TRAIN_ONLY=1 \
  bash redteam/iter11/run_reference.sh > "$OUT/fit_kodim04.log" 2>&1 &
P1=$!
wait $P0; echo "kodim02 fits rc=$?"
wait $P1; echo "kodim04 fits rc=$?"
echo "[$(date +%T)] fits done"

# Score the reference fits and the scratch fits of the two images with the same
# evaluator engine (eval/train/evaluate.py building blocks, GT from data/kodak).
python3 - "$CK" "$OUT" <<'PYEOF' 2>&1 | grep -v -i warn
import json, os, sys, torch
from eval.train import evaluate as engine
ck, out = sys.argv[1], sys.argv[2]
ids = ['kodim02', 'kodim04']
rows = {'relu_mlp_adam': 'relu_mlp', 'relu_mlp_muon': 'relu_mlp',
        'relu_ffn_adam': 'relu_ffn', 'relu_ffn_muon': 'relu_ffn'}
device = engine.pick_device('cuda')
targets = engine.load_targets(ids)
lp = engine.LPIPSMetric(device)
scored = {}
for name, root in (('reference', 'checkpoints/core_fullbatch_beta09'), ('rerun', ck)):
    recs = engine.discover_records(engine.resolve_path(root), ids)
    for row, arch in rows.items():
        _, per_image, check = engine.score_row(row, arch, recs, targets, device, lp, ids)
        scored[(name, row)] = (per_image, check)
summary = {}
for img in ids:
    for row in rows:
        a = torch.load(os.path.join('checkpoints/core_fullbatch_beta09', img, f'{row}_weights.pt'),
                       map_location='cpu', weights_only=True)
        b = torch.load(os.path.join(ck, img, f'{row}_weights.pt'), map_location='cpu', weights_only=True)
        a = a.get('model_state', a); b = b.get('model_state', b)
        wdiff = max(float((a[k].float() - b[k].float()).abs().max()) for k in a)
        m_ref = scored[('reference', row)][0][img]
        m_new = scored[('rerun', row)][0][img]
        summary[f'{img}/{row}'] = {'max_abs_weight_diff': wdiff, 'reference': m_ref, 'rerun': m_new,
                                   'delta': {k: round(m_new[k] - m_ref[k], 6) for k in m_ref},
                                   'rerun_check': scored[('rerun', row)][1]}
json.dump(summary, open(os.path.join(out, 'summary.json'), 'w'), indent=2)
for k, v in summary.items():
    d = v['delta']
    print(f"{k:24s} wdiff={v['max_abs_weight_diff']:.3g} psnr_ref={v['reference']['psnr']:.4f} "
          f"dPSNR={d['psnr']:+.4f} dSSIM={d['ssim']:+.5f} dLPIPS={d['lpips']:+.5f}")
PYEOF
echo "[$(date +%T)] done"
