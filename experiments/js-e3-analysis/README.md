# E3 Step 1 results inventory

Run from the repository root on `js/e3-soft-runs` using the existing environment with pandas, PyArrow and `posbias`:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/js-e3-analysis/test_collect_results.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/js-e3-analysis/collect_results.py --jobs 8
```

The collector uses the active authenticated `gcloud` account to list evaluation objects and copy only the required artifacts into the ignored `cache/` directory. It requests the exact listed generation of each object and reuses matching cached bytes. It inventories 54 E3 units and 12 E1 baseline units. Only this directory receives the cache and regenerated output files. An existing local mirror can be inspected with `--local-root /path/to/mirror`, where the mirror contains `runs/e3/` and `runs/e1/` in their original layouts.

## Validation

E3 completion requires the three payload files and `complete.json`. The marker's identity must match the saved configuration and its SHA-256 values must match the saved payload bytes. The validator checks the formal model, vLLM backend, full-split configuration, prompt version, and prediction schema. It checks saved counts against the predictions and compares each saved point estimate with `posbias.metrics`. Undefined values emitted by the evaluator as `NaN` are retained as undefined. Saved intervals are copied for inspection as single-run intervals.

E1 uses the earlier three-file contract. The documented `teacher__s0` is a single Teacher reference and `text__s0` through `text__s2` are separate Text runs. The E1 report is test-only. The E1 evaluator and build guide describe all three splits, which are checked independently. The E1 configs may omit the frozen dataset hash and evaluator settings. Pair alignment cannot establish metadata missing from those configs.

One complete E3 run per split serves as the alignment reference, in the declared condition and seed order. Alignment checks exact pair IDs and compares prompt IDs and human labels on shared pairs after checking both orders. Each split uses the same reference for E3 and E1. The collector loads one projected Parquet file at a time. It records pair mismatches and settings differences separately from artifact completeness. Matching settings means equality of the recorded comparison fields. Adapter identity is validated within each unit and expected to differ across trained runs.

## Outputs

| Output | Contents |
| --- | --- |
| `outputs/completeness.csv` | All 54 E3 units with file-level accessibility, object generations, validation issues, and evaluation metadata |
| `outputs/metrics_long.csv` | One row per readable saved metrics artifact, with separate greedy and constrained columns, overall unit status, and saved greedy CI JSON |
| `outputs/baseline_inventory.csv` | Teacher and three Text seeds for each split, with artifact, metadata, and alignment status |
| `outputs/alignment_summary.csv` | Prediction key checks and counts and examples for missing, extra, or inconsistent pairs, plus settings comparisons |
| `outputs/summary.md` | Completeness by condition and split, baseline coverage, discrepancies, and Step 2 readiness |

`complete` means the individual unit passed its artifact checks. `invalid` means available bytes failed validation. An E3 unit with payload files and no marker is `incomplete`. `missing_files` identifies a partially present payload, including a marker whose referenced file is absent. `missing` means no required object was listed for that unit. `inaccessible` records permission, network, or generation-read failures. The file-level states and issues columns retain additional details when a unit has more than one problem.

The formal evaluator's saved intervals use 1,000 bootstrap replicates. The build guide reserves 2,000 for final paired inference. Step 1 keeps the saved values at individual-seed granularity.
