#!/bin/bash
# Reproduce the gym reference end to end (fits, scoring, validation).
# Assumes the container is built and scripts/download.sh has been run.
# scripts/run.sh is resumable: finished fits are skipped.
set -e
cd /home/user
bash scripts/run.sh
echo "=== Reproduction complete: scoring/scores.json, scores_train.json, scores_test.json ==="
