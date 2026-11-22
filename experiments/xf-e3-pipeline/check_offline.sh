#!/usr/bin/env bash
# Test both dependencies in a disposable snapshot; never switch/merge the user's branches.
set -euo pipefail
ENTRY_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON_BIN="$(uv run --no-sync python -c 'import sys; print(sys.executable)')"
SNAPSHOT="$(mktemp -d "${TMPDIR:-/tmp}/e3-check.XXXXXX")"
trap 'rm -rf "$SNAPSHOT"' EXIT
git archive origin/kw/e1-gold-rerun | tar -x -C "$SNAPSHOT"
git archive origin/kc/e3-distillation-recipes experiments/kc-e3 | tar -x -C "$SNAPSHOT"
cp "$ENTRY_DIR/train_e3.py" "$ENTRY_DIR/eval_e3.py" "$ENTRY_DIR/test_entry.py" \
  "$ENTRY_DIR/run_formal.py" "$ENTRY_DIR/VALIDATION.json" \
  "$SNAPSHOT/experiments/kc-e3/"
cd "$SNAPSHOT"
PYTHONPATH="$SNAPSHOT/src" "$PYTHON_BIN" -m pytest experiments/kc-e3/test_entry.py -q
