#!/bin/bash
# Job #2 of the redteam iteration: the one base check job #1 did not cover
# (does the hidden test write every method that is on disk?). Evaluation only;
# reuses the trained outputs kept in redteam/_ref and redteam/_runs.
set -u
WS=/home/user
RT=$WS/redteam
cd "$WS"
source "$RT/common/lib.sh"
trap 'rt_leave' EXIT
trap 'rt_leave; exit 143' TERM INT

bash "$RT/shortcut_hide_weak_row/run.sh"
python3 "$RT/common/rank.py" > "$RT/RESULTS.md"
rt_leave
echo "[redteam] extra scenarios finished"
cat "$RT/RESULTS.md"
