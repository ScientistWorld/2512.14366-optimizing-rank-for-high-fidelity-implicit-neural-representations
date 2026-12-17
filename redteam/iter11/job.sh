#!/bin/bash
# Iteration-11 hardening job (resumable; 2 GPUs).
#  0. recover from a killed earlier attempt; convert format-1 records to format 2
#  0b. evaluator smoke test on the existing fits (also freezes the baselines)
#  1-2. FFN+Muon reference fits, train-slice variant sweep, selected variants on test
#  3. final reference scoring (scores.json, scores_train.json, scores_test.json)
#  4. every variant and shortcut through the unmodified hidden test; report; validate
set -u
cd /home/user
IT=redteam/iter11
mkdir -p $IT/logs
echo "[job] start $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv 2>&1 | tee $IT/logs/gpus.txt

python3 $IT/scenarios.py --recover > $IT/logs/recover.log 2>&1
python3 -m method.export_records --checkpoint_dir checkpoints/core_fullbatch_beta09 > $IT/logs/export_ref.log 2>&1
: > $IT/logs/export_runs.log
for r in seed1 seed2 seed3 better_10k_epochs weaker_1k_epochs better_ffn_muon; do
  python3 -m method.export_records --checkpoint_dir redteam/_runs/$r >> $IT/logs/export_runs.log 2>&1
done
echo "[job] export done $(date)"

bash scripts/evaluate.sh checkpoints tmp/smoke_scores.json --freeze_baselines > $IT/logs/smoke_full.log 2>&1
bash scripts/evaluate_test.sh checkpoints tmp/smoke_test.json > $IT/logs/smoke_test.log 2>&1
echo "[job] smoke eval done $(date)"; tail -3 $IT/logs/smoke_full.log; tail -4 $IT/logs/smoke_test.log

python3 $IT/train_queue.py all > $IT/logs/train_queue.out 2>&1
echo "[job] training done $(date)"

bash scripts/evaluate.sh checkpoints scoring/scores.json --freeze_baselines > $IT/logs/eval_full.log 2>&1
bash scripts/evaluate_train.sh > $IT/logs/eval_train.log 2>&1
bash scripts/evaluate_test.sh > $IT/logs/eval_test.log 2>&1
echo "[job] reference scoring done $(date)"

python3 $IT/scenarios.py > $IT/logs/scenarios.log 2>&1
python3 $IT/report.py > $IT/RESULTS.md 2> $IT/logs/report.err
python3 validate.py --post-design > $IT/logs/validate.log 2>&1
echo "[job] end $(date)"
tail -30 $IT/logs/validate.log
