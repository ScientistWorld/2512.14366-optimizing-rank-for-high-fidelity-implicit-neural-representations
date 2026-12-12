#!/bin/bash
# Base check: run the hidden test with no arguments on the gym exactly as it is
# (its own checkpoints/ tree and scoring/scores_train.json) and compare with the
# committed scoring/scores_test.json. Restores the committed scores afterwards.
set -u
source /home/user/redteam/common/lib.sh
OUT=$RT/check_gym_reference
rt_leave            # make sure the gym's own checkpoints/ is in place
mkdir -p "$BK"
for f in scores_train.json scores_test.json; do
  [ -f "$BK/$f" ] || cp "$WS/scoring/$f" "$BK/$f"
done
rm -f "$WS/scoring/scores_test.json"
rt_hidden_test "$OUT"
rt_leave
