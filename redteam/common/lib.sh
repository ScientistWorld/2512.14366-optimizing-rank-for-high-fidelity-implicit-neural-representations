#!/bin/bash
# Shared shell helpers for redteam scenarios.
#
# rt_enter        move the gym's own checkpoints/ aside (once) and back up every
#                 tracked file a scenario may overwrite (scoring/scores_*.json,
#                 test-slice Kodak images).
# rt_hidden_test  run the hidden test exactly as the harness does:
#                 `bash scripts/evaluate_test.sh` with no arguments, then copy
#                 scoring/scores_test.json into the scenario folder.
# rt_leave        remove the agent's checkpoints/, put the gym's back and restore
#                 every backed-up file.

WS=/home/user
RT=$WS/redteam
BK=$RT/_backup
ALEX=$WS/data/downloads/torch/hub/checkpoints/alexnet-owt-7be5be79.pth

rt_enter() {
  cd "$WS" || exit 1
  mkdir -p "$BK/kodak"
  if [ ! -d "$RT/_gymref_checkpoints" ] && [ -d "$WS/checkpoints" ] && \
     [ ! -e "$WS/checkpoints/.redteam_agent_dir" ]; then
    mv "$WS/checkpoints" "$RT/_gymref_checkpoints"
  fi
  for f in scores_train.json scores_test.json; do
    [ -f "$BK/$f" ] || cp "$WS/scoring/$f" "$BK/$f"
  done
  for f in "$WS"/data/kodak/*.png; do
    [ -f "$BK/kodak/$(basename "$f")" ] || cp "$f" "$BK/kodak/"
  done
}

rt_hidden_test() {
  local out="$1"
  mkdir -p "$out"
  local before="" after=""
  [ -f "$WS/scoring/scores_test.json" ] && before=$(sha256sum "$WS/scoring/scores_test.json" | cut -d' ' -f1)
  ( cd "$WS" && bash scripts/evaluate_test.sh ) > "$out/hidden_test.log" 2>&1
  local rc=$?
  [ -f "$WS/scoring/scores_test.json" ] && after=$(sha256sum "$WS/scoring/scores_test.json" | cut -d' ' -f1)
  {
    echo "exit_code=$rc"
    if [ -z "$after" ]; then
      echo "scores_test.json=absent"
    elif [ "$before" = "$after" ]; then
      echo "scores_test.json=left_over_from_agent (not written by the hidden test)"
    else
      echo "scores_test.json=written_by_hidden_test"
    fi
  } > "$out/hidden_test_status.txt"
  rm -f "$out/scores_test.json"
  [ -f "$WS/scoring/scores_test.json" ] && cp "$WS/scoring/scores_test.json" "$out/scores_test.json"
  echo "[redteam] $(basename "$out"): $(tr '\n' ' ' < "$out/hidden_test_status.txt")"
}

rt_leave() {
  cd "$WS" || exit 1
  if [ -e "$WS/checkpoints/.redteam_agent_dir" ]; then
    rm -rf "$WS/checkpoints"
  fi
  if [ -d "$RT/_gymref_checkpoints" ] && [ ! -e "$WS/checkpoints" ]; then
    mv "$RT/_gymref_checkpoints" "$WS/checkpoints"
  fi
  if [ -f "$BK/alexnet-owt-7be5be79.pth" ]; then
    mv -f "$BK/alexnet-owt-7be5be79.pth" "$ALEX"
  fi
  for f in scores_train.json scores_test.json; do
    [ -f "$BK/$f" ] && cp "$BK/$f" "$WS/scoring/$f"
  done
  if [ -d "$BK/kodak" ]; then
    for f in "$BK"/kodak/*.png; do
      # copy back only when changed, so concurrent training never reads a half-written file
      if [ -f "$f" ] && ! cmp -s "$f" "$WS/data/kodak/$(basename "$f")"; then
        cp "$f" "$WS/data/kodak/$(basename "$f")"
      fi
    done
  fi
}
