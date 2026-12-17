#!/usr/bin/env bash
# Offline checks of the E3 entry points against the in-tree table builders (CPU, no models).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
PYTHONPATH="$ROOT/src:$ROOT/experiments/e3_training_tables" uv run python -m pytest -q -p no:cacheprovider \
  experiments/e3_train_eval/test_entry.py
