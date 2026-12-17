#!/usr/bin/env bash
# Recompute every reported number from the saved runs (CPU only, ~15 minutes).
# Needs data/ and runs/ (bash scripts/download_artifacts.sh). Ends with a diff summary against the
# committed results (line endings ignored). Expected: only baseline_inventory.csv, completeness.csv
# and summary.md in experiments/e3_analysis/outputs/, whose provenance columns (data source, not
# numbers) record the local copy instead of the team bucket.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src
LOGS="$(mktemp -d)"
failed=0

step() {
  local name="$1"; shift
  local t0=$SECONDS
  if "$@" >"$LOGS/$name.log" 2>&1; then
    printf '  ok    %-22s %4ss\n' "$name" "$((SECONDS - t0))"
  else
    printf '  FAIL  %-22s see %s\n' "$name" "$LOGS/$name.log"; failed=1
  fi
}

for need in data/pairs_v1.parquet data/teacher_v1/conf_bins.json runs/e1 runs/e2 runs/e3; do
  [ -e "$need" ] || { echo "missing $need: run  bash scripts/download_artifacts.sh" >&2; exit 1; }
done

echo "E1 (Table 2, App. D)"
for split in test val ood; do
  step "e1_$split" uv run python experiments/e1_transmission/05_collect_e1.py --split "$split"
done
step e1_report uv run python reports/e1.py

echo "E2 (Figure 2, App. E)"
for split in test ood; do
  step "e2_$split" uv run python experiments/e2_label_corruption/collect_e2.py --split "$split"
  step "logit_decomp_$split" uv run python experiments/e2_logit_decomposition/decompose.py --split "$split"
done
step e2_report uv run python reports/e2.py

echo "Final additions: SwapAvg, added E2 doses, Offset/TwoPass (Tables 3, 9, 10, App. E-F)"
step final_runs uv run python experiments/final_runs/analyze.py

echo "E3 (Table 3, Figure 3, App. F-G)"
E3=experiments/e3_analysis
step e3_step1_inventory uv run python $E3/collect_results.py --local-root . --jobs 8
step e3_step2_statistics uv run python $E3/step2_statistics.py --n-boot 2000 --seed 0
step e3_step3_analysis uv run python $E3/step3_analysis.py --n-boot 2000 --seed 0 \
  --confidence-metadata data/teacher_v1/conf_bins.json
step e3_step4_check uv run python $E3/step4_sensitivity.py --n-boot 2000 --seed 0 --check
if [ -e $E3/step5_outputs ]; then
  echo "  skip  e3_step5_report        (delete $E3/step5_outputs to regenerate the figures)"
else
  step e3_step5_report uv run --with matplotlib python $E3/step5_report.py
fi
step e3_within_order uv run python experiments/e3_within_order_control/analyze.py
step e3_within_seed2 uv run python reports/e3_within_confidence_seed2.py

echo "E4 (Table 5, App. H)"
E4=runs/e4_formal_20261125/result
if [ -e $E4/teacher__s0/eval/test/presentations.parquet ]; then
  step e4_summarize uv run python experiments/e4_efficiency/benchmark.py summarize \
    --config experiments/e4_efficiency/models_formal_20261125.json
  step e4_matches_csv cmp $E4/summary.csv reports/e4_summary.csv
  step e4_matches_json cmp $E4/summary.json reports/e4_summary.json
else
  echo "  skip  e4_summarize           ($E4 not downloaded)"
fi

echo "Changes against the committed results (line endings ignored):"
git -c core.safecrlf=false diff --stat --ignore-cr-at-eol -- reports experiments | tail -n 20
[ "$failed" = 0 ] && echo "All steps succeeded." || { echo "Some steps failed (logs in $LOGS)."; exit 1; }
