#!/usr/bin/env bash
# E2 sweep, seed-2 share: trains the 8 seed-2 runs on a second VM and uploads each finished run
# folder to the team bucket. The main VM evaluates all 24 runs. See SEED2_HANDOFF.md.
#
# Run from the repo root, checked out at 9521c69 (the commit the main VM trains with), inside tmux.
# The script itself is copied out of the repo first, so the checkout stays clean:
#   git show origin/nw/e2-seed2-handoff:experiments/nw-e2-corruption/train_seed2.sh > ~/train_seed2.sh
#   bash ~/train_seed2.sh
#
# Safe to re-run after a VM stop: finished runs are skipped (their upload is repeated, a no-op),
# and an interrupted run resumes from its last checkpoint.
set -uo pipefail  # NOT -e: one failed run should not stop the others

EXPECTED_SHA=9521c6976f7cddb7a4cb0627f87f56382baeb3d0
BUCKET_RUNS="gs://fme-team-bucket/runs/e2"
LOG_DIR="$HOME/e2_seed2_logs"   # outside runs/, so nothing extra is uploaded
declare -A PCT=([0.25]=25 [0.5]=50 [0.75]=75 [1.0]=100)

if [ "$(git rev-parse HEAD)" != "$EXPECTED_SHA" ]; then
  echo "HEAD is $(git rev-parse --short HEAD), expected ${EXPECTED_SHA:0:7}. Run: git checkout --detach ${EXPECTED_SHA:0:7}"
  exit 1
fi
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "Uncommitted changes in the checkout; the runs must come from a clean ${EXPECTED_SHA:0:7}."
  git status --short
  exit 1
fi
if ! grep -q '^GRAD_SCALING = "mean"' src/posbias/train.py || ! grep -q '^MICRO_BATCH = 2' src/posbias/train.py; then
  echo "src/posbias/train.py does not have GRAD_SCALING = \"mean\" and MICRO_BATCH = 2"
  exit 1
fi
if [ ! -f data/pairs_v1.parquet ]; then
  echo "data/pairs_v1.parquet missing: gcloud storage cp gs://fme-team-bucket/data/pairs_v1.parquet data/"
  exit 1
fi
mkdir -p "$LOG_DIR"

# Same order as run_all.sh on the main VM (q outer, mode inner).
for q in 0.25 0.5 0.75 1.0; do
  for mode in dir noise; do
    name="${mode}-q${PCT[$q]}__s2"
    if [ ! -f "runs/e2/${name}/train_config.json" ]; then
      echo ">> training ${name}  ($(date '+%F %T'))"
      uv run python -u experiments/nw-e2-corruption/train_e2.py \
        --mode "$mode" --q "$q" --seed 2 --micro-batch 2 2>&1 | tee -a "${LOG_DIR}/${name}.log"
    fi
    if [ -f "runs/e2/${name}/train_config.json" ]; then
      echo ">> uploading ${name}"
      gcloud storage rsync -r "runs/e2/${name}" "${BUCKET_RUNS}/${name}"
    else
      echo ">> ${name} did not finish; see ${LOG_DIR}/${name}.log"
    fi
  done
done

n_done=$(ls runs/e2/*__s2/train_config.json 2>/dev/null | wc -l)
echo ">> ${n_done}/8 seed-2 runs finished and uploaded  ($(date '+%F %T'))"
