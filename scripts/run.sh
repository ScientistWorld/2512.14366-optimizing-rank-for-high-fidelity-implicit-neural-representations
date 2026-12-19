#!/bin/bash
# Iteration-11 final verification job (temporary entry point). The reference
# pipeline lives in redteam/iter11/run_reference.sh and is copied back to this
# path after the job.
set -u
cd /home/user
bash redteam/iter11/verify_job.sh
