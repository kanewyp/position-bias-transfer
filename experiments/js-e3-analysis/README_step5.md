# E3 Step 5 publication bundle

From the repository root:

```bash
PYTHONPATH=src uv run --with matplotlib python experiments/js-e3-analysis/step5_report.py
PYTHONPATH=src:experiments/js-e3-analysis uv run --with matplotlib python -m pytest experiments/js-e3-analysis/test_step5.py
```

Matplotlib and Pillow are needed only for rendering; `uv run --with matplotlib` provides them without changing the project environment.

The build reads the saved Step 1–4 CSVs, validates the units, reproduces seed summaries from saved metrics, cross-checks contrast and interaction values, and re-derives every matched-agreement verdict with `posbias.metrics.matched_agreement`. It uses saved bootstrap intervals. It creates `step5_outputs/` once and stops if that directory already exists; the tests verify the existing bundle without rebuilding it.

The bundle contains five CSV/Markdown table pairs (recipes, temperature, filtering, matched agreement with the Teacher, robustness checks), six 300-dpi PNGs, the English results report, and a validation manifest with the SHA-256 of every input CSV and each figure's source. Tables use fractional values; figures show rates as percentages and differences as percentage points. Sample SD across student seeds is distinct from the paired prompt-bootstrap CI. OOD is supporting evidence.
