#!/bin/bash
# Base check (missing values): the agent method was interrupted on every test image (records without final checkpoint); the hidden test crashes and writes nothing.
# Puts the agent-side state in place, runs the hidden test with no arguments
# (bash scripts/evaluate_test.sh), keeps scores in this folder, restores.
set -u
source /home/user/redteam/common/lib.sh
OUT=$RT/check_failed_run_crash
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
    write_record(PROPOSED, i, pred_src=ref_png(i, PROPOSED), final=False, note='interrupted run')
write_scores_train(METHODS)
EOF
if [ $? -ne 0 ]; then
  echo "exit_code=prep_failed" > "$OUT/hidden_test_status.txt"
  rt_leave
  exit 1
fi
rt_hidden_test "$OUT"
rt_leave
