# reports/

Final figures and tables for the paper and slides (small PNG/PDF/CSV, committed).
Every file here must be reproducible from saved runs: put the generating script next to it
(e.g. `reports/e2_dose_response.py` -> `reports/e2_dose_response.png`).

## Supplementary E3 results

- [Within-order confidence control: all three seeds](e3_within_confidence_three_seed.md):
  VM-verified complete val/test/OOD results, means and seed SDs, paired prompt-bootstrap
  comparisons and verification manifest. This supersedes the seed-2-only snapshot below.
- [Within-order confidence control: seed 2](e3_within_confidence_seed2.md):
  exploratory val/test/OOD aggregates transcribed from VM logs, selection diagnostics,
  provenance and verification limits. The adjacent script regenerates the report and CSV
  from the archived aggregate snapshot; it does not rerun model evaluation.
