# E3 Step 2 statistical evaluation

From the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/js-e3-analysis/test_statistics.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/js-e3-analysis/step2_statistics.py --n-boot 2000 --seed 0
```

The statistic entry point has a distinct name to keep it from shadowing Python's standard-library `statistics` module when running Step 1. The default run uses only the Step 1 cache. If a cached prediction or E3 completion marker is absent, `--download-missing` reads that exact GCS object generation recorded in Step 1. A missing, incomplete, or misaligned input stops the analysis before replacing any output files.

## Protocol

- Greedy verdicts are primary. All 66 units are checked against Step 1 and shared metric calculations, including the single Teacher run per split. Each E3 prediction file is also checked against the cached completion marker's SHA-256.
- Compute each metric within a seed, then take the arithmetic mean of the three metrics and their sample SD (`ddof=1`). Teacher has one observation and no SD. `abs_B_pos` is the mean of per-seed absolute biases, with the absolute value taken after each run's signed bias is calculated.
- For each split, the inputs must agree on exact pair IDs, prompt IDs and human labels. One bootstrap replicate draws as many prompt clusters as observed, with replacement. Each selected prompt contributes all its pairs on each occurrence. All models and training seeds within a split use the same draws. A fixed RNG seed creates a separate deterministic NumPy stream for each split in Val, Test, OOD order.
- For efficiency, call the shared metric implementation on each observed pair state. For the four primitive contrast metrics, every eligible pair contributes a constant to that metric's denominator. Sum the shared per-pair scores and counts of eligible pairs per prompt. Multiply by prompt multiplicities to obtain each resampled metric. Take absolute bias after reconstructing signed bias within each run. This yields the same metrics as explicitly duplicating sampled pairs.
- Take recipe minus reference for corresponding seed IDs. The replicate's seed-mean difference is the mean of those three differences, equivalently the difference of the two separately computed seed means. Numeric seed IDs implement the protocol's common seed labels. E1 Text uses its original trainer, E3 uses the shared trainer, and filter recipes can change the training examples or schedule. Pairing the IDs does not imply independent trained runs or identical training RNG histories.
- The 95% interval uses the 2.5th and 97.5th percentiles of paired differences. The build and project guides use the lower endpoint of a two-sided 90% interval (5th percentile) for matched agreement. The task also calls for a one-sided 90% bound (10th percentile). Both are labeled in the outputs. The E1 collector provides the resampling pattern and computes test-only 95% intervals. The E3 evaluator's saved 1,000-replicate single-run intervals are retained in Step 1 and are not used for these new paired intervals.
- Intervals are conditional on the trained runs and measure prompt-sampling uncertainty. Sample SDs describe variation across the observed seeds. Intervals are per metric and contrast, with no multiplicity adjustment. If any point or replicate is undefined, its status and counts are recorded and its percentile fields are blank. No undefined values are imputed or discarded to manufacture an interval.

## Output columns

All files are in `outputs/`. Rows preserve the original metric units, typically fractions or signed differences in fractions.

| File | Key and values |
| --- | --- |
| `seed_summary.csv` | `split`, `condition`, `metric` identify a row. `n_seeds` is the number of expected observed runs. `s0`, `s1`, `s2` are individual seed values. `mean` weights those runs equally. `sample_sd` is their sample SD and is blank for Teacher. `status` flags undefined seed metrics. |
| `paired_comparisons.csv` | `split`, `left`, `right`, `metric` identify a contrast. `n_matched_seeds` counts corresponding seed labels. `left_mean` and `right_mean` are the two seed means. `difference` is left minus right. `difference_s0` through `difference_s2` are corresponding seed differences. `difference_seed_sd` is their descriptive sample SD. Interval and replicate fields refer to the seed-mean difference. |
| `bootstrap_summary.csv` | The contrast key plus `aggregation` selects the seed-mean difference or one corresponding seed difference. `difference` is the full-split estimate. `n_pairs` and `n_prompt_clusters` are full-split counts. `n_boot` is the number of requested draws. `rng_seed` is the base seed. |
| `step2_summary.md` | Human-readable seed summaries and 95% intervals for every contrast on every split, with validation and scope notes. |

Both comparison CSVs use `ci95_low` and `ci95_high` for the two-sided 95% bounds, `ci90_two_sided_low` for the 5th percentile, and `lower90_one_sided` for the 10th percentile. `valid_replicates` and `undefined_replicates` count finite and undefined paired differences, respectively. `status` is `ok`, `undefined_point`, or `undefined_replicates`.

The legacy E1 configs do not record backend, pair limit, maximum model length, bootstrap count or the frozen-input hash. Their exact pair and prompt alignment is independently verified. Step 2 leaves validation-based recipe selection, matched-agreement verdicts, and the hypothesis analyses to later steps.
