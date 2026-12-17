#!/usr/bin/env bash
# Train and evaluate the additional E1 Gold seeds (default s3 s4 s5), then sync to the bucket.
# Run INSIDE tmux on the VM, from a clean checkout of the branch that contains this file:
#   bash experiments/e1_transmission/run_gold_seeds.sh          # seeds 3 4 5
#   bash experiments/e1_transmission/run_gold_seeds.sh 4 5      # a subset, e.g. after the VM was stopped
# Safe to re-run: 06_retrain_gold.py skips finished seeds, posbias.train resumes an interrupted
# seed from its checkpoint, and evaluation is skipped where eval/ood/metrics.json already exists.
set -uo pipefail  # no -e: every failure is handled explicitly below
cd "$(git rev-parse --show-toplevel)"
export PATH="$HOME/.local/bin:$PATH"

if [ "$#" -eq 0 ]; then set -- 3 4 5; fi
SEEDS=("$@")
LOG="runs/e1/_pipeline_logs/gold-seeds"
mkdir -p "$LOG"
status() { echo "$* $(date -u +%FT%TZ)" | tee -a "$LOG/status.txt"; }

if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "Uncommitted changes: commit and pull before training"; exit 1
fi
status "START commit $(git rev-parse --short HEAD) seeds ${SEEDS[*]}"

# 1) Train each seed (about 110 min each on one L4), pushing after every seed.
for s in "${SEEDS[@]}"; do
  uv run python experiments/e1_transmission/06_retrain_gold.py --seed "$s" 2>&1 | tee -a "$LOG/train-gold-s$s.log"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then status "FAILED train s$s"; exit 1; fi
  status "trained s$s"
  make push-runs > "$LOG/push-train-s$s.log" 2>&1 || status "push failed after training s$s (continuing)"
done

# 2) Evaluate each seed on val/test/ood (about 20 min each), pushing after every seed.
for s in "${SEEDS[@]}"; do
  if [ -f "runs/e1/gold__s$s/eval/ood/metrics.json" ]; then status "eval s$s already done"; continue; fi
  uv run python experiments/e1_transmission/04_eval_trained.py --condition gold --seed "$s" 2>&1 | tee -a "$LOG/eval-gold-s$s.log"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then status "FAILED eval s$s"; exit 1; fi
  status "evaluated s$s"
  make push-runs > "$LOG/push-eval-s$s.log" 2>&1 || status "push failed after eval s$s (continuing)"
done

# 3) Summary line first, so the final push also carries it to the bucket.
n=0
for s in "${SEEDS[@]}"; do
  for sp in val test ood; do [ -f "runs/e1/gold__s$s/eval/$sp/metrics.json" ] && n=$((n + 1)); done
done
status "ALL DONE: $n of $((3 * ${#SEEDS[@]})) eval splits present"
make push-runs > "$LOG/push-final.log" 2>&1 || status "final push failed"