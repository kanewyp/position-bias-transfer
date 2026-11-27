# E3 Step 5 publication bundle

From the repository root on `js/e3-soft-runs`:

```bash
/Users/perona/anaconda3/bin/python -B experiments/js-e3-analysis/step5_report.py
/Users/perona/anaconda3/bin/python -B experiments/js-e3-analysis/test_step5.py
```

Use an existing Python with Matplotlib and Pillow. The project virtual environment on this machine has neither package. The rendering command uses the existing Anaconda environment and does not install dependencies. A temporary Matplotlib config directory is created within the analysis directory during rendering.

The build reads the saved Step 1–4 CSVs, validates the units, reproduces seed summaries from saved metrics, cross-checks contrast and interaction values, and verifies matching flags against the frozen rules. It uses saved bootstrap intervals. It creates `step5_outputs/` once and stops if that directory already exists. The tests verify the existing bundle without rebuilding it.

The bundle contains five CSV/Markdown table pairs, six 300-dpi PNGs, the standalone English results report, and a validation manifest with the SHA-256 of every input CSV and each figure's source. Tables use fractional values. Figures show rates as percentages and effect differences as percentage points. Sample SD across student seeds is distinct from the paired prompt-bootstrap CI. The Teacher reference has no seed uncertainty bar.

The report retains the frozen matched-agreement result, labels all four sensitivities POST-HOC, discloses the original stratification confound and forced A/B tie-break, and treats OOD as supporting evidence.
