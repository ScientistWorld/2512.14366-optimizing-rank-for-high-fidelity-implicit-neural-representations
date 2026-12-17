#!/bin/bash
# Iteration-11 hardening job. The reference pipeline lives in
# redteam/iter11/run_reference.sh and is restored to this path after the job.
set -u
cd /home/user
bash redteam/iter11/job.sh
