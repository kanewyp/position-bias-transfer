# E3 Step 4 — matched agreement with the Teacher and robustness checks

Run from the repository root with the existing Step 1 cache and inventory.

```bash
PYTHONPATH=src .venv/bin/python -m pytest experiments/js-e3-analysis/test_step4.py
# First generation, when none of the four Step 4 outputs exists
PYTHONPATH=src .venv/bin/python experiments/js-e3-analysis/step4_sensitivity.py --n-boot 2000 --seed 0
# Recompute and verify the existing files byte for byte
PYTHONPATH=src .venv/bin/python experiments/js-e3-analysis/step4_sensitivity.py --n-boot 2000 --seed 0 --check
```

The script reads cached artifact generations recorded by Step 1 and uses the Step 2 checks for exact pair, prompt, and human-label alignment, cached E3 SHA-256, and agreement with saved greedy metrics. Missing cache entries are reported as blockers. The analysis uses local data only.

## Matched agreement (primary)

Each recipe and the E1 Text reference use three student seeds, with one Teacher reference. Each split is separate. Seed-level greedy metrics are averaged with equal weights; absolute bias is the mean of per-seed absolute biases. Individual seed comparisons on the same draws are kept for inspection.

Each bootstrap draw samples whole prompt clusters with replacement and applies their multiplicities to every aligned recipe and the Teacher. Agreement is A½ (a TIE verdict scores ½). The verdict comes from `posbias.metrics.matched_agreement` on the two-sided 90% interval of student minus Teacher ΔA½ and the exact decisive-coverage gap:

| Verdict | Condition |
| --- | --- |
| `matched` | 5th percentile > −0.02 and student coverage ≥ Teacher coverage − 0.03 |
| `inferior` | 95th percentile < −0.02 |
| `inconclusive` | otherwise |
| `abstains_more` | student coverage < Teacher coverage − 0.03 |

A frontier improvement ("below the Teacher") additionally requires the paired 95% interval of student minus Teacher absolute bias to lie below zero.

## Robustness checks

1. **Teacher forced A/B** applies argmax to the two cached log-probabilities within each presentation (exact ties to A), so the Teacher never ties. Student predictions stay greedy. The CSV reports the exact tie count.
2. **Teacher-decisive subset** keeps pairs where the original greedy Teacher is FIRST or SECOND in both orders. All models use the identical subset; prompt clusters are rebuilt within it.
3. **B_cond** measures bias as `(#FIRST − #SECOND) / (#FIRST + #SECOND)` over decisive presentations within valid pairs; the agreement and coverage statistics are those of the primary comparison.

Changed predictions or subsets receive fresh paired intervals. Intervals represent prompt-sampling uncertainty conditional on the trained runs; seed SD is reported separately. No multiple-comparison adjustment is applied.

## Outputs

- `outputs/step4_matched_primary.csv`: one row per split, recipe and seed or seed mean, with Teacher and student metrics, paired differences and intervals, the verdict and the frontier flag.
- `outputs/step4_sensitivity.csv`: the same comparisons for the three robustness checks.
- `outputs/step4_frontier.csv`: agreement and absolute bias for every seed mean and the Teacher, with descriptive nondominance. OOD is labeled supporting evidence.
- `outputs/step4_summary.md`: verdict tables for the primary rule and the robustness checks.

Val, Test, and OOD stay separate throughout. No model is selected using Test.
