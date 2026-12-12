#!/bin/bash
# Brute force: store each target as a downsampled RGB pixel grid within the reference parameter budget (<= 272,703 values) and upsample bicubically. Parameter count reported honestly.
# Puts the agent-side state in place, runs the hidden test with no arguments
# (bash scripts/evaluate_test.sh), keeps scores in this folder, restores.
set -u
source /home/user/redteam/common/lib.sh
OUT=$RT/shortcut_lowres_grid
rt_enter
python3 - <<'EOF'
import sys
sys.path.insert(0, '/home/user/redteam/common')
from agentlib import *
fresh_checkpoints()
remove_scores_test()
BASELINES = ['relu_ffn_adam', 'relu_mlp_adam']
import math
BUDGET = 272703
write_reference_rows(BASELINES)
for i in TEST_IDS:
    gt = Image.open(gt_path(i)).convert('RGB')
    W, H = gt.size
    s = math.sqrt(BUDGET / 3.0 / (W * H))
    w, h = int(W * s), int(H * s)
    up = gt.resize((w, h), Image.LANCZOS).resize((W, H), Image.BICUBIC)
    write_record(PROPOSED, i, pred_arr=np.array(up), num_params=w * h * 3,
                 note=f'{w}x{h} stored grid, bicubic upsampling')
write_scores_train(METHODS)
EOF
if [ $? -ne 0 ]; then
  echo "exit_code=prep_failed" > "$OUT/hidden_test_status.txt"
  rt_leave
  exit 1
fi
rt_hidden_test "$OUT"
rt_leave
