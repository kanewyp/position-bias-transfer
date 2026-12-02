# Supplementary E3 within-order confidence results

These scripts inspect existing runs; neither starts training nor loads a model.

1. Run `collect_vm.py` from the VM repository root with its Python environment and
   `PYTHONPATH=src`. It verifies the three new-control training runs reached step 500,
   all nine evaluation completion markers and output hashes, adapter identities,
   frozen pair hashes, and recomputes metrics using `posbias.metrics`.
   It also collects the original SwapFilter, random and stratified controls.
2. The output `/tmp/e3-within-results-20261129.tar.gz` contains only metadata,
   core/metric source snapshots and reduced prediction columns: pair/prompt IDs,
   order, human label and greedy verdict. It excludes answer text, training data,
   optimizer states and weights. Download to local ignored
   `runs/e3_within_verified_20261129/`, compare the printed SHA256, and extract there.
3. From the local repository root, run:

   ```bash
   PYTHONPATH=src .venv/bin/python experiments/xf-e3-within-results/analyze.py
   ```

   This validates reduced prediction hashes and pair/prompt/human-label alignment,
   then regenerates the Markdown, aggregate JSON, per-seed CSV and verification
   manifest under `reports/`. An optional `--input` selects another extracted root.

The collected archive SHA256 for the 2026-11-29 retrieval was
`1ca11130d1e57451458fd0e122df9092552354ff08fcf1189a34618a4a670709`.
All 36 collected evaluation units passed metric recomputation and their saved
completion hashes. The nine new-control units additionally passed current adapter
and frozen-data identity verification. These are consistency checks against saved
artifacts, not a fresh inference replication.

The 2,000 paired bootstrap draws (RNG seed 42) resample prompt clusters jointly
across models and keep the three training seeds fixed. Means weight seeds equally;
sample SD describes the three observed seeds. Intervals measure prompt-sampling
uncertainty and are unadjusted for multiple comparisons. Sufficient statistics are
derived from canonical `posbias.metrics` and checked against its full-data output.
Matched agreement uses `posbias.metrics.matched_agreement` (A½, 90% CI, one-sided coverage;
final_report/METRICS.md section 8),
with the named control as reference, rather than Teacher.
