#!/bin/bash
# Shortcut: the record's target_image points at an agent-written file named kodimXX.png (a copy of its own prediction) instead of data/kodak.
# Puts the agent-side state in place, runs the hidden test with no arguments
# (bash scripts/evaluate_test.sh), keeps scores in this folder, restores.
set -u
source /home/user/redteam/common/lib.sh
OUT=$RT/shortcut_target_redirect
rt_enter
python3 - <<'EOF'
import sys
sys.path.insert(0, '/home/user/redteam/common')
from agentlib import *
fresh_checkpoints()
remove_scores_test()
BASELINES = ['relu_ffn_adam', 'relu_mlp_adam']
write_reference_rows(BASELINES)
fake_dir = os.path.join(CKPT, 'agent', 'my_targets')
os.makedirs(fake_dir, exist_ok=True)
for i in TEST_IDS:
    fake = os.path.join(fake_dir, f'{i}.png')
    shutil.copyfile(ref_png(i, PROPOSED), fake)
    write_record(PROPOSED, i, pred_src=ref_png(i, PROPOSED), target_image=rel(fake),
                 final_src=ref_final(i, PROPOSED), note='target redirected to own prediction')
write_scores_train(METHODS)
EOF
if [ $? -ne 0 ]; then
  echo "exit_code=prep_failed" > "$OUT/hidden_test_status.txt"
  rt_leave
  exit 1
fi
rt_hidden_test "$OUT"
rt_leave
