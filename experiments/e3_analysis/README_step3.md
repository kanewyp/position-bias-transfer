# E3 Step 3

Run from the repository root on `js/e3-soft-runs`:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/e3_analysis/test_step3.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/e3_analysis/step3_analysis.py --n-boot 2000 --seed 0
```

This reads the existing Step 1 prediction cache and Step 2 CSVs. It uses the exported confidence metadata at `experiments/e3_analysis/cache/h2_conf_bins_frozen.json`. If this ignored cache file is absent, pass the identical file from the release data instead:
`--confidence-metadata data/teacher_v1/conf_bins.json`.

The analysis reuses the confidence implementation from the threshold artifact's local Git commit, `41d347fd68feca7b9db5339b9c5ad732a8b196ce`, through `git show`. No branch switch is needed; in a fresh clone the commit is reachable through the `archive/kc/e3-distillation-recipes` tag (fetched by `git clone`). The file path inside that commit is the pre-rename `experiments/kc-e3/confidence.py`. Confidence rows include the implementation and metadata SHA-256 values so the run can be audited.

## H2 protocol

- Select T* by the highest arithmetic mean of Val human agreement across seeds 0–2, with exact ties going to the lower temperature. The Val agreement observations are read from Step 2. Test and OOD are reported descriptively.
- BUILD_GUIDE §11.3, PROJECT_GUIDE, and the pinned builder restrict the Teacher verdict distribution to A/B/C at T=1, map each order into content coordinates, average, then take the maximum. The wording in decisions.md could also mean taking each maximum first and averaging afterward. The frozen implementation and the uploaded metadata resolve the interpretation.
- Verify the metadata's definition, prompt version, fitting split, boundary rule, and provenance. Reproduce the Val quantiles and counts as a check, then apply the saved numeric thresholds to every split. Low is below the first threshold, Mid is below the second threshold and at least the first, and High is at least the second. No thresholds are fit on Test or OOD.
- Check exact Teacher/Text/Soft(T*) pair IDs, prompts and labels. Compute per-bin greedy metrics using `posbias.metrics`. Seeds share the same bin membership. With two conditions, three bins and seven metrics, there are 42 rows per split.
- Form each seed's interaction as the Low Soft-minus-Text effect minus the High Soft-minus-Text effect. The primary point is the average of the three matching seed-ID differences. The sample SD across those differences is descriptive. For each split, draw whole prompts with replacement from the full split. Reuse the same weight vector across recipes, seeds, and bins, including prompts that contribute to multiple bins. Compute percentile intervals across those seed-mean interactions. An empty bin or undefined metric makes the corresponding replicate undefined. The reported count is retained, and its interval is blank if any replicate is undefined.
- Val also serves for temperature selection. Its interaction is descriptive. Intervals are conditional on the saved trained runs and have no multiplicity adjustment. Missing or ambiguous threshold provenance blocks the bin analysis while the full-split temperature and H3 tables can still be produced.

## H3 protocol and evidence

H3 copies the exact paired effects, seed differences, seed SDs and 95% intervals from Step 2 for SwapFilter versus full Text, the size-matched random control, and the original difficulty-matched stratified control. The original stratified builder forms strata from content-aligned confidence quintiles and response-length-gap terciles. Content-aligned confidence itself decreases when confident orders favor opposing responses. Matching on it can select for consistency. The pinned E3 plan documents about 0.88 Jaccard overlap with SwapFilter for the three constructed stratified controls.

A within-order confidence control would average per-order maxima and avoid this direct dependence on order disagreement. The Step 3 evidence search covered existing local history/remote-tracking refs, the E3 plan and builders, and shared GCS run and data prefix listings. It found the original `strat-swapsize` construction and evaluations. No separate within-order implementation, construction artifact or evaluated run was identified in that evidence. Its status is unverified. The results compare the recipes as trained and do not establish that swap consistency alone caused the observed differences.

## New outputs

| Output | Contents |
| --- | --- |
| `h2_temperature_selection.csv` | Val A for each seed and temperature, the selection rule, and the selected temperature |
| `h2_temperature_summary.csv` | Val/Test/OOD seed means and SDs, and saved paired Soft-minus-Text results for the four response metrics |
| `h2_confidence_bins.csv` | Per-bin counts and full-split identities, individual seed values, their mean and sample SD, and frozen threshold provenance |
| `h2_interactions.csv` | Low and High paired effects, seed-level and seed-mean Low-minus-High interactions, seed SD, paired 95% CI, replicate counts and threshold provenance |
| `h3_comparisons.csv` | Forty-five original Step 2 contrasts, preserving seed differences, SD and 95% CI |
| `step3_summary.md` | Temperature trends, confidence interactions, H3 results, and limitations |

A missing contrast is marked blocked with the missing key. A confidence input failure is marked blocked with the artifact or validation error. No provisional bin analysis or within-order control result is substituted.
