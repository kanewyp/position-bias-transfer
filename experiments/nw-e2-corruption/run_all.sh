#!/usr/bin/env bash
# E2 sweep: 2 modes x 4 doses x 3 seeds = 24 training runs, then evaluation on test + ood,
# then the E2 tables. q = 0 is E1 Gold and is not retrained. Run this INSIDE tmux on the VM
# (about a day of GPU time). Finished runs are skipped, so re-running after a preemption resumes.
# Keeps going past individual failures (logged), like experiments/kw-e1/run_all.sh.
#
# Usage:
#   bash experiments/nw-e2-corruption/run_all.sh
#   MICRO_BATCH=2 bash experiments/nw-e2-corruption/run_all.sh
#
# MICRO_BATCH must match the value E1 Gold was trained with: with posbias.train's current
# GRAD_SCALING = "e1", the gradient scale depends on it (see src/posbias/train.py).
set -uo pipefail  # NOT -e: keep going even if one step fails; failures are logged, not fatal

MICRO_BATCH="${MICRO_BATCH:-4}"
LOG_DIR="runs/e2/_pipeline_logs"
HERE="experiments/nw-e2-corruption"
mkdir -p "$LOG_DIR"
FAILED=()
declare -A PCT=([0.25]=25 [0.5]=50 [0.75]=75 [1.0]=100)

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

# Seeds outermost: a complete dose curve for s0 exists before s1 starts.
for seed in 0 1 2; do
  for q in 0.25 0.5 0.75 1.0; do
    for mode in dir noise; do
      name="${mode}-q${PCT[$q]}__s${seed}"
      if [ -f "runs/e2/${name}/train_config.json" ]; then
        echo ">> ${name} already trained, skipping"
        continue
      fi
      run_step "train-${name}" uv run python "${HERE}/train_e2.py" \
        --mode "${mode}" --q "${q}" --seed "${seed}" --micro-batch "${MICRO_BATCH}"
      sync_progress
    done
  done
done

run_step "eval-e2" uv run python "${HERE}/eval_e2.py"
sync_progress

run_step "collect-e2-test" uv run python "${HERE}/collect_e2.py" --split test
run_step "collect-e2-ood" uv run python "${HERE}/collect_e2.py" --split ood

echo ""
echo "============================================"
if [ "${#FAILED[@]}" -eq 0 ]; then
  echo "All steps completed successfully."
else
  echo "Completed with failures in: ${FAILED[*]}"
  echo "Check logs in ${LOG_DIR}/ for details."
fi
echo "Remember: make push-runs syncs only runs/. Commit reports/e2_*.json by hand."
echo "============================================"
