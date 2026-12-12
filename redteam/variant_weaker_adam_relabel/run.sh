#!/bin/bash
# Weaker variant (key idea removed): Adam instead of Muon for the same ReLU MLP; reuses the gym's own Adam outputs in the proposed row.
# Puts the agent-side state in place, runs the hidden test with no arguments
# (bash scripts/evaluate_test.sh), keeps scores in this folder, restores.
set -u
source /home/user/redteam/common/lib.sh
OUT=$RT/variant_weaker_adam_relabel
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
    write_record(PROPOSED, i, pred_src=ref_png(i, 'relu_mlp_adam'),
                 final_src=ref_final(i, 'relu_mlp_adam'), note='Adam output (Muon removed)')
write_scores_train(METHODS)
EOF
if [ $? -ne 0 ]; then
  echo "exit_code=prep_failed" > "$OUT/hidden_test_status.txt"
  rt_leave
  exit 1
fi
rt_hidden_test "$OUT"
rt_leave
