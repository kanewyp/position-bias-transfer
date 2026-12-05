# reports/

Final figures and tables for the paper and slides (small PNG/PDF/CSV, committed).
Every file here must be reproducible from saved runs: put the generating script next to it
(e.g. `reports/e2_dose_response.py` -> `reports/e2_dose_response.png`).

## Result files

- [E1 results](e1.md) and [E2 results](e2.md): generated tables for every split (`e1.py`, `e2.py`).
- [Final additions](final_runs.md): SwapAvg, E2 doses 12.5% and 37.5%, prediction from Gold, Offset and
  TwoPass, and the full recipe table with A½ (`experiments/kw-final-runs/analyze.py`). Numbers in
  `final_runs.json`; one row per new run and split in `final_runs_per_run.csv`.
- [E3 within-order confidence control](e3_within_confidence_three_seed.md): val/test/OOD means and
  seed SDs, paired comparisons with SwapFilter and the verification manifest
  (`experiments/xf-e3-within-results/analyze.py`).
- [Within-order control: selection diagnostics](e3_within_confidence_seed2.md): overlap with
  SwapFilter, confidence and length-gap matching, and training-label metrics for seeds 0–2.
