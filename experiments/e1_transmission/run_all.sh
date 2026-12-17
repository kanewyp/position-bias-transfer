#!/usr/bin/env bash
# One-shot E1 remaining pipeline: Gold x3 seeds, Text x3 seeds, evaluate all 6 adapters,
# collect the final table. Run this INSIDE tmux (can take several hours).
# Continues past individual failures (logged) so one bad seed doesn't block the rest.
#
# Usage:
#   bash experiments/e1_transmission/run_all.sh
#   MICRO_BATCH=2 bash experiments/e1_transmission/run_all.sh   # if the default OOMs
set -uo pipefail  # NOT -e: keep going even if one step fails; failures are logged, not fatal

MICRO_BATCH="${MICRO_BATCH:-4}"
LOG_DIR="runs/e1/_pipeline_logs"
mkdir -p "$LOG_DIR"
FAILED=()

run_step() {
  local name="$1"; shift
  echo ""
  echo ">> ${name}"
  if "$@" 2>&1 | tee "${LOG_DIR}/${name}.log"; then
    echo ">> ${name} OK"
  else
    echo ">> ${name} FAILED (see ${LOG_DIR}/${name}.log)"
    FAILED+=("${name}")
  fi
}

sync_progress() {
  echo ">> syncing progress to bucket..."
  make push-runs 2>&1 | tail -5 || echo "   (push-runs failed, continuing anyway)"
}

for seed in 0 1 2; do
  run_step "train-gold-s${seed}" uv run python experiments/e1_transmission/03_train.py \
    --condition gold --seed "${seed}" --micro-batch "${MICRO_BATCH}"
  sync_progress
done

for seed in 0 1 2; do
  run_step "train-text-s${seed}" uv run python experiments/e1_transmission/03_train.py \
    --condition text --seed "${seed}" --micro-batch "${MICRO_BATCH}"
  sync_progress
done

for condition in gold text; do
  for seed in 0 1 2; do
    run_step "eval-${condition}-s${seed}" uv run python experiments/e1_transmission/04_eval_trained.py \
      --condition "${condition}" --seed "${seed}"
  done
done
sync_progress

run_step "collect-e1" uv run python experiments/e1_transmission/05_collect_e1.py

echo ""
echo "============================================"
if [ "${#FAILED[@]}" -eq 0 ]; then
  echo "All steps completed successfully."
else
  echo "Completed with failures in: ${FAILED[*]}"
  echo "Check logs in ${LOG_DIR}/ for details."
fi
echo "============================================"