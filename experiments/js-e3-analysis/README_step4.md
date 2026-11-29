# E3 Step 4 — frozen match and post-hoc sensitivities

Run from the repository root with the existing Step 1 cache and inventory.

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/js-e3-analysis/test_step4.py
# First generation, when none of the four Step 4 outputs exists
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/js-e3-analysis/step4_sensitivity.py --n-boot 2000 --seed 0
# Recompute and verify the existing files byte for byte
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/js-e3-analysis/step4_sensitivity.py --n-boot 2000 --seed 0 --check
```

The script reads cached artifact generations recorded by Step 1 and uses the Step 2 checks for exact pair, prompt, and human-label alignment, cached E3 SHA-256, and agreement with saved greedy metrics. Missing cache entries are reported as blockers. The analysis uses local data only. The CLI creates new outputs exclusively or verifies existing outputs in memory with `--check`.

## Frozen primary match

Each recipe and the E1 Text reference use three student seeds, with one Teacher reference. Each split is separate. Compute seed-level greedy metrics, then average the three student metrics with equal weights. Absolute bias is the mean of the absolute bias within each seed. Teacher is evaluated once per prompt resample. As a companion to the seed-mean result, the tables show individual seed comparisons on the same draws. The seed-mean row includes sample SDs (`ddof=1`).

Each bootstrap draw samples whole prompt clusters with replacement and applies their multiplicities to every aligned recipe and Teacher. The lower endpoint of the two-sided 90% Agreement interval is the 5th percentile of student minus Teacher. Agreement passes strictly above −0.02. Coverage passes for an absolute gap at most 0.03, including the exact boundary. Coverage is computed from decisive-pair counts. A formal improvement also requires the upper endpoint of the paired 95% interval for student minus Teacher absolute bias to be below zero. A recipe that fails matching is ineligible even if its descriptive bias is lower. The 95% columns on those rows are diagnostics.

## Post-hoc variants

1. **One-sided coverage** keeps greedy predictions and all frozen-sample results. It changes only the coverage criterion to student minus Teacher ≥ −0.03. The original paired draws and intervals apply because the data and statistics are identical.
2. **Teacher forced A/B** applies argmax to the two cached log-probabilities within each presentation, with exact ties assigned to A by first argmax. Student predictions stay greedy. Teacher and paired intervals are recomputed on the full sample. The CSV reports the exact tie count. The tie convention is an analysis choice for this variant.
3. **Teacher-decisive subset** uses the original greedy Teacher to retain pairs with FIRST or SECOND in both orders. All students and Teacher use the identical subset. Prompt clusters are rebuilt within that restricted sample and resampled for new paired intervals.
4. **B_cond** uses `(#FIRST − #SECOND) / (#FIRST + #SECOND)` over decisive presentations within the same valid pairs as primary B_pos. If either order is INVALID, the entire pair is excluded. TIE contributes to neither count. A zero denominator is undefined. Agreement and coverage retain the primary definitions; signed and absolute conditional-bias intervals are newly computed. The bias columns for this variant are named `B_cond` and `abs_B_cond`.

Changed predictions or subsets receive fresh paired intervals. Percentile intervals are blank with explicit statuses if the point estimate or any replicate is undefined. Confidence intervals represent prompt-sampling uncertainty conditional on the trained runs. Seed SD measures descriptive variation and is not included in those intervals. No multiple-comparison adjustment is applied.

## Outputs

- `outputs/step4_matched_primary.csv` contains 84 frozen rows. Each row gives the split, recipe, seed or seed mean, Teacher and Student metrics, paired differences and intervals, Agreement and coverage pass flags, and formal improvement status.
- `outputs/step4_sensitivity.csv` contains the same comparisons for the four post-hoc variants (336 rows). Post-hoc bias support is distinct from formal eligibility. `n_pairs` and `n_prompt_clusters` specify the sample for each variant.
- `outputs/step4_frontier.csv` contains 87 rows, including one Teacher point per split and the E1 Text reference. Descriptive nondominance considers all seed means and the Teacher point within each split. A point is dominated if another has at least as much agreement and no more absolute bias, with one strict improvement. Formal eligibility comes from the frozen comparison alone. OOD is labeled supporting evidence. Frontier coordinates preserve individual student seeds as well.
- `outputs/step4_summary.md` summarizes the frozen and post-hoc outcomes. Missing inputs and undefined statistics are reported independently from rule failures.

Val, Test, and OOD stay separate throughout. No model or threshold is selected using Test. The legacy E1 records omit some evaluation settings, although the aligned pair metadata and saved greedy metrics were verified.
