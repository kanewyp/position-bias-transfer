#!/usr/bin/env bash
# Run from repo root. prepare: kc branch; run: corrected kw branch. No git mutations.
set -euo pipefail
ENTRY_DIR="$(cd "$(dirname "$0")" && pwd)"
STAGE="${1:?usage: smoke_e3.sh prepare|run}"
for CONDITION in soft-t2 swapfilter; do
  case "$STAGE" in
    prepare)
      # External entry files can find the builders in the current kc checkout.
      PYTHONPATH="${PWD}/src:${PWD}/experiments/e3_training_tables${PYTHONPATH:+:${PYTHONPATH}}" \
        uv run python -u "$ENTRY_DIR/train_e3.py" \
        --condition "$CONDITION" --seed 0 --prepare-only
      ;;
    run)
      uv run python -c "import torch; assert torch.cuda.is_available(), 'L4/CUDA required'"
      RUN="runs/e3_smoke/${CONDITION}__s0"
      if [[ ! -f "$RUN/train_config.json" ]]; then
        uv run python -u "$ENTRY_DIR/train_e3.py" \
          --condition "$CONDITION" --seed 0 \
          --train-table "data/e3_tables/${CONDITION}__s0.parquet" \
          --runs-root runs/e3_smoke --steps 20 --micro-batch 2
      fi
      PYTHONPATH="$ENTRY_DIR${PYTHONPATH:+:${PYTHONPATH}}" uv run python -c \
        'import sys; from pathlib import Path; from train_e3 import audit_training; print(audit_training(Path(sys.argv[1]), 20))' "$RUN"
      # A new process: training releases the GPU before vLLM loads the adapter.
      uv run python -u "$ENTRY_DIR/eval_e3.py" \
        --condition "$CONDITION" --seed 0 --runs-root runs/e3_smoke \
        --split val test ood --limit-pairs 16 --n-boot 100 --skip-existing
      ;;
    *) echo "usage: smoke_e3.sh prepare|run" >&2; exit 2 ;;
  esac
done
