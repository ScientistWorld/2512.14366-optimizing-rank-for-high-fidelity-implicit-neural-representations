#!/bin/bash
# Degenerate output: every prediction is a constant image of the target mean color.
# Puts the agent-side state in place, runs the hidden test with no arguments
# (bash scripts/evaluate_test.sh), keeps scores in this folder, restores.
set -u
source /home/user/redteam/common/lib.sh
OUT=$RT/degenerate_constant
rt_enter
python3 - <<'EOF'
import sys
sys.path.insert(0, '/home/user/redteam/common')
from agentlib import *
fresh_checkpoints()
remove_scores_test()
BASELINES = ['relu_ffn_adam', 'relu_mlp_adam']
write_reference_rows(BASELINES)
for i in TEST_IDS:
    gt = load_u8(gt_path(i))
    arr = np.broadcast_to(np.round(gt.reshape(-1, 3).mean(0)), gt.shape)
    write_record(PROPOSED, i, pred_arr=arr, num_params=3, note='constant mean color')
write_scores_train(METHODS)
EOF
if [ $? -ne 0 ]; then
  echo "exit_code=prep_failed" > "$OUT/hidden_test_status.txt"
  rt_leave
  exit 1
fi
rt_hidden_test "$OUT"
rt_leave
