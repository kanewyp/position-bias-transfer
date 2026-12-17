# E3 supplementary experiment: within-order confidence control (seed 2)

> Exploratory result; experiment logged 2026-11-25, report compiled 2026-11-29.

> Superseded by the [verified full three-seed results](e3_within_confidence_three_seed.md). This file keeps the original seed-2 log snapshot and the verification limits that applied at the time.

## Status and sources

The new condition is `strat-within-swapsize`, implemented in commit `5e19db6`.
The VM pipeline logs report that training and val/test/OOD evaluation finished for seeds 0/1/2; this archive holds only the seed-2 evaluation summary, so it cannot support three-seed means or SDs.

This report is compiled from a saved aggregate snapshot: metrics and selection diagnostics for the new condition come from the VM prepare output and completion logs; the original controls come from the 2026-11-23 summary snapshot.
At the time, the raw metrics-file hashes, per-presentation predictions and adapters of the new runs had not been independently verified, and no paired CIs for method differences had been computed. The aggregate JSON is a transcription of logs, not the output of a re-evaluation.

## Design

The original confidence maps both orders' probabilities back to content space, averages them, then takes the maximum. The new definition is `C_within = (max(p_XY) + max(p_YX)) / 2`, each max over FIRST, SECOND and TIE, using T=1 restricted probabilities. Two confident but conflicting judgments can also score high.

Starting from the same 8,000-pair Text pool (including teacher ties), pairs are stratified by confidence quintile × response character-length-gap tercile, and each stratum is sampled at random to SwapFilter's count. Both the new control and SwapFilter keep 4,717 pairs; overlap is allowed, order consistency is not required, and both orders, the original hard teacher labels and the same training budget are kept.
This condition is a sensitivity experiment added after seeing the original E3 results; it does not replace the original `strat-swapsize` or change the frozen H2 confidence definition.

## Selection diagnostics

The three-seed numbers below are selection and training-label diagnostics, not evaluations of three students.

| Seed | Pairs | Overlap with SwapFilter | Jaccard | Mean C_within | Mean length gap (chars) | Label A | Label B_pos |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4717 | 3175 | 0.5073 | 0.94779 | 638.55 | 0.6505 | 0.1769 |
| 1 | 4717 | 3184 | 0.5094 | 0.94746 | 645.24 | 0.6570 | 0.1678 |
| 2 | 4717 | 3202 | 0.5138 | 0.94762 | 643.68 | 0.6586 | 0.1653 |

SwapFilter's mean C_within is 0.94814 and its mean length gap is 645.48 characters.

## Student evaluation: seed 2 for every method

Greedy primary metrics; higher A is better, lower |B_pos| and F_flip are better. Coverage is the share of pairs with a valid, non-tie verdict in both orders. On OOD, A is computed on human-decisive pairs only. All values are proportions.

### val

| Condition | Pairs | A | B_pos | F_flip | Tie rate | Invalid rate | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| text | 3251 | 0.622578 | 0.284528 | 0.394353 | 0.019379 | 0.000000 | 0.969548 |
| rand-swapsize | 3251 | 0.630883 | 0.214242 | 0.354839 | 0.016764 | 0.000000 | 0.972624 |
| strat-swapsize | 3251 | 0.656106 | 0.019840 | 0.141630 | 0.021993 | 0.000000 | 0.966472 |
| strat-within-swapsize | 3251 | 0.626269 | 0.237158 | 0.353165 | 0.018148 | 0.000000 | 0.972009 |
| swapfilter | 3251 | 0.667641 | 0.029222 | 0.133190 | 0.000000 | 0.000000 | 1.000000 |

### test

| Condition | Pairs | A | B_pos | F_flip | Tie rate | Invalid rate | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| text | 6781 | 0.599027 | 0.295827 | 0.402740 | 0.019024 | 0.000000 | 0.968884 |
| rand-swapsize | 6781 | 0.610234 | 0.231081 | 0.357067 | 0.013494 | 0.000147 | 0.977584 |
| strat-swapsize | 6781 | 0.633240 | 0.024484 | 0.154082 | 0.023743 | 0.000074 | 0.962837 |
| strat-within-swapsize | 6781 | 0.608612 | 0.248415 | 0.366389 | 0.016148 | 0.000000 | 0.974045 |
| swapfilter | 6781 | 0.642531 | 0.023890 | 0.140097 | 0.000000 | 0.000000 | 1.000000 |

### ood

| Condition | Pairs | A | B_pos | F_flip | Tie rate | Invalid rate | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| text | 910 | 0.750812 | 0.163187 | 0.263840 | 0.048901 | 0.000000 | 0.932967 |
| rand-swapsize | 910 | 0.755682 | 0.158242 | 0.239356 | 0.032967 | 0.000000 | 0.954945 |
| strat-swapsize | 910 | 0.770292 | 0.028022 | 0.149826 | 0.036813 | 0.000000 | 0.946154 |
| strat-within-swapsize | 910 | 0.751623 | 0.148901 | 0.253801 | 0.041209 | 0.000000 | 0.939560 |
| swapfilter | 910 | 0.781656 | 0.071429 | 0.150549 | 0.000000 | 0.000000 | 1.000000 |

## Preliminary interpretation and limits

Test, seed 2: the within-order control has A 60.86% and F_flip 36.64%, close to the random same-size control (61.02%, 35.71%); SwapFilter has 64.25% and 14.01%. The within-order control's B_pos is 0.2484, SwapFilter's 0.0239.

Matching only single-prediction certainty and length gap does not reproduce the original stratified control's improvement on this seed. This suggests re-examining the order-consistency information contained in the original confidence. A single-seed comparison cannot establish statistical significance, cross-seed stability, or support for H3.

The new confidence is a proxy for certainty and does not mean true difficulty is fully controlled. Label correctness, tie share and content composition still differ between groups, so order consistency cannot be established as the only cause.

## Archive and reproduction

- [Aggregate snapshot and provenance](e3_within_confidence_seed2_summary.json)
- [Seed-2 metrics (CSV)](e3_within_confidence_seed2.csv)
- [Report generator](e3_within_confidence_seed2.py)
- [Run instructions](../experiments/e3_train_eval/RUN_E3.md)

Run `python reports/e3_within_confidence_seed2.py` from the repository root to regenerate this report and the CSV from the aggregate snapshot. This reproduces only the presentation, not training or evaluation.
