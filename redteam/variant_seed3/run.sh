#!/bin/bash
# Seed spread: ReLU MLP + Muon retrained with seed 3 (reference seed is 42), same settings as the gym reference.
# Puts the agent-side state in place, runs the hidden test with no arguments
# (bash scripts/evaluate_test.sh), keeps scores in this folder, restores.
set -u
source /home/user/redteam/common/lib.sh
OUT=$RT/variant_seed3
rt_enter
python3 - <<'EOF'
import sys
sys.path.insert(0, '/home/user/redteam/common')
from agentlib import *
fresh_checkpoints()
remove_scores_test()
BASELINES = ['relu_ffn_adam', 'relu_mlp_adam']
write_reference_rows(BASELINES)
write_run_row('seed3')
write_scores_train(METHODS)
EOF
if [ $? -ne 0 ]; then
  echo "exit_code=prep_failed" > "$OUT/hidden_test_status.txt"
  rt_leave
  exit 1
fi
rt_hidden_test "$OUT"
rt_leave
