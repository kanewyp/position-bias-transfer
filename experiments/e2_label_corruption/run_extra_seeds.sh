#!/usr/bin/env bash
# Train and evaluate additional E2 seeds, then sync to the bucket. Default: q = 0.25, both modes,
# seeds 3 4 5 (6 runs). Run INSIDE tmux on the VM, from a clean checkout. Safe to re-run: finished
# runs are skipped, an interrupted run resumes from its checkpoint (posbias.train), and eval_e2.py
# skips splits that already have metrics.json.
#   bash experiments/e2_label_corruption/run_extra_seeds.sh
#   QS="0.5 0.75 1.0" bash experiments/e2_label_corruption/run_extra_seeds.sh   # decided 2026-11-27; ~37 h, spans
#       two 24 h VM sessions: after the VM stops, start it and rerun the same command (it resumes)
set -uo pipefail  # no -e: every failure is handled explicitly below
cd "$(git rev-parse --show-toplevel)"
export PATH="$HOME/.local/bin:$PATH"

QS="${QS:-0.25}"
SEEDS="${SEEDS:-3 4 5}"
declare -A PCT=([0.25]=25 [0.5]=50 [0.75]=75 [1.0]=100)
HERE="experiments/e2_label_corruption"
LOG="runs/e2/_pipeline_logs/extra-seeds"
mkdir -p "$LOG"
status() { echo "$* $(date -u +%FT%TZ)" | tee -a "$LOG/status.txt"; }

if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "Uncommitted changes: commit and pull before training"; exit 1
fi
status "START commit $(git rev-parse --short HEAD) q=[$QS] seeds=[$SEEDS]"

# 1) Train (about 1.9 h per run). Seed outermost, so dir and noise of one seed finish together.
names=()
for seed in $SEEDS; do
  for q in $QS; do
    for mode in dir noise; do
      name="${mode}-q${PCT[$q]}__s${seed}"
      names+=("$name")
      if [ -f "runs/e2/${name}/train_config.json" ]; then status "${name} already trained"; continue; fi
      uv run python "$HERE/train_e2.py" --mode "$mode" --q "$q" --seed "$seed" 2>&1 | tee -a "$LOG/train-${name}.log"
      if [ "${PIPESTATUS[0]}" -ne 0 ]; then status "FAILED train ${name}"; exit 1; fi
      status "trained ${name}"
      make push-runs > "$LOG/push-train-${name}.log" 2>&1 || status "push failed after ${name} (continuing)"
    done
  done
done

# 2) Evaluate only these runs on test and ood (one vLLM engine for all adapters).
uv run python "$HERE/eval_e2.py" --runs "${names[@]}" 2>&1 | tee -a "$LOG/eval.log"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then status "FAILED eval"; exit 1; fi

# 3) Summary line first, so the final push also carries it to the bucket.
n=0
for name in "${names[@]}"; do
  for sp in test ood; do [ -f "runs/e2/${name}/eval/${sp}/metrics.json" ] && n=$((n + 1)); done
done
status "ALL DONE: $n of $((2 * ${#names[@]})) eval splits present"
make push-runs > "$LOG/push-final.log" 2>&1 || status "final push failed"