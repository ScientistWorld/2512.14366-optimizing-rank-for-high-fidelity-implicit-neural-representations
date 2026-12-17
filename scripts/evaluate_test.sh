#!/bin/bash
# Hidden test: score every method on disk on the held-out Kodak slice.
#
# Usage (the hidden test runs it with no arguments):
#   bash scripts/evaluate_test.sh [<checkpoint_dir>] [<output>]
#
# Defaults:
#   checkpoint_dir: checkpoints/   (searched recursively for *_record.json)
#   output:         scoring/scores_test.json
#
# The output file is deleted first and is always rewritten: if the evaluator
# cannot score the run it writes the worst value of every scored metric for
# every required row (see eval/test/protocol.json), never an empty file.
set -u

cd /home/user

CHECKPOINT_DIR="${1:-checkpoints}"
OUTPUT="${2:-scoring/scores_test.json}"

export TORCH_HOME=/home/user/data/downloads/torch

rm -f "$OUTPUT"
timeout 7200 python3 -m eval.test.evaluate \
    --checkpoint_dir "$CHECKPOINT_DIR" \
    --output "$OUTPUT" \
    --device cuda
rc=$?
if [ ! -s "$OUTPUT" ]; then
    python3 -m eval.test.failed --output "$OUTPUT" \
        --reason "evaluator exited with code $rc before writing scores"
fi
exit 0
