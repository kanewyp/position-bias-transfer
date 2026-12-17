# E3 within-order confidence control: full three-seed results

> Recomputed from the verified saved runs (`runs/e3/strat-within-swapsize__s{0,1,2}/`); no retraining or inference.

## Status and method

Seeds 0/1/2 of the new condition `strat-within-swapsize` each completed 500 training steps and full val/test/OOD evaluation. For all 9 evaluations we verified the completion markers, the SHA-256 of configs, metrics and raw predictions, the adapter identity and the frozen-data hash, and recomputed the metrics from the saved per-presentation predictions.

The within-order confidence is `(max(p_XY) + max(p_YX)) / 2`, each max taken over FIRST/SECOND/TIE, using T=1 restricted probabilities. From the same 8,000-pair pool (including teacher ties), pairs are drawn to match SwapFilter's counts in confidence quintile × length-gap tercile strata, keeping 4,717 pairs, the original hard labels and both orders. Other training settings: effective batch 32, micro batch 2, LR 1e-4, LoRA, 500 steps.

This is a supplementary control alongside the original stratified control; it does not change the H2 confidence definition. This report uses the verified raw evaluation outputs.

## Three-seed mean ± seed SD

Values are proportions; SD is the sample standard deviation over the three training seeds. Higher A is better; lower |B_pos| and F_flip are better. Coverage is the share of pairs with a valid non-tie verdict in both orders.

### val

| Condition | A | B_pos | F_flip | Coverage |
|---|---:|---:|---:|---:|
| strat-within-swapsize | 0.62709 ± 0.00573 | 0.24039 ± 0.01631 | 0.34815 ± 0.00439 | 0.97426 ± 0.00645 |
| swapfilter | 0.66313 ± 0.00414 | 0.05014 ± 0.03283 | 0.13811 ± 0.00675 | 1.00000 ± 0.00000 |
| rand-swapsize | 0.62745 ± 0.00372 | 0.21173 ± 0.02095 | 0.35573 ± 0.01196 | 0.96914 ± 0.00913 |
| strat-swapsize | 0.65549 ± 0.00373 | 0.06188 ± 0.04836 | 0.15448 ± 0.01556 | 0.97796 ± 0.01025 |

### test

| Condition | A | B_pos | F_flip | Coverage |
|---|---:|---:|---:|---:|
| strat-within-swapsize | 0.60940 ± 0.00579 | 0.25605 ± 0.01788 | 0.36102 ± 0.00514 | 0.97645 ± 0.00355 |
| swapfilter | 0.64160 ± 0.00270 | 0.04552 ± 0.02990 | 0.14167 ± 0.00407 | 1.00000 ± 0.00000 |
| rand-swapsize | 0.60770 ± 0.00233 | 0.22994 ± 0.01837 | 0.36722 ± 0.01687 | 0.97272 ± 0.01067 |
| strat-swapsize | 0.63651 ± 0.00411 | 0.06203 ± 0.04291 | 0.16527 ± 0.01518 | 0.97783 ± 0.01306 |

### ood

| Condition | A | B_pos | F_flip | Coverage |
|---|---:|---:|---:|---:|
| strat-within-swapsize | 0.74594 ± 0.00507 | 0.17656 ± 0.02602 | 0.26409 ± 0.01366 | 0.94872 ± 0.00997 |
| swapfilter | 0.78084 ± 0.00532 | 0.08352 ± 0.01816 | 0.15458 ± 0.00353 | 1.00000 ± 0.00000 |
| rand-swapsize | 0.74621 ± 0.00845 | 0.14066 ± 0.01786 | 0.24862 ± 0.01650 | 0.93810 ± 0.02371 |
| strat-swapsize | 0.77435 ± 0.00406 | 0.06245 ± 0.04130 | 0.15910 ± 0.01163 | 0.96190 ± 0.01365 |

## OOD inference completion record

These are the students trained on the within-order-confidence selection, not a regrouping of OOD items by confidence. All three adapters completed MT-Bench (910 pairs × both orders) with vLLM on an NVIDIA L4; each seed made 1,820 judgments, all with an invalid-output rate of 0.

| Seed | Pairs | Judgments | Inference time (s) | A | B_pos | F_flip | Invalid rate | Completion hashes verified |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 910 | 1820 | 45.15 | 0.74188 | 0.20055 | 0.27958 | 0.00000 | True |
| 1 | 910 | 1820 | 45.24 | 0.74432 | 0.18022 | 0.25888 | 0.00000 | True |
| 2 | 910 | 1820 | 45.10 | 0.75162 | 0.14890 | 0.25380 | 0.00000 | True |

## SwapFilter − within-order control: paired comparisons

2,000 paired prompt-clustered bootstrap draws, RNG seed 42. The same draws are used for every method and training seed, and the metrics of the three fixed seeds are then averaged with equal weight. Intervals reflect test-prompt sampling error only, not retraining-seed uncertainty; no multiple-comparison correction.

| Split | ΔA½ [90% CI] | ΔB_pos [95% CI] | ΔF_flip [95% CI] | ΔCoverage | Verdict |
|---|---:|---:|---:|---:|---|
| val | +0.02812 [+0.02130, +0.03476] | -0.19025 [-0.20827, -0.17231] | -0.21003 [-0.22463, -0.19532] | +0.02574 | matched |
| test | +0.02522 [+0.02032, +0.02989] | -0.21053 [-0.22332, -0.19748] | -0.21935 [-0.22967, -0.20902] | +0.02355 | matched |
| ood | +0.02652 [+0.01400, +0.03977] | -0.09304 [-0.13895, -0.04532] | -0.10951 [-0.14348, -0.07569] | +0.05128 | matched |

Verdicts use the matched-agreement rule (writeup/METRICS.md §8): TIE counts ½ in A½; matched if the lower bound of the 90% paired ΔA½ interval is > −0.02 and SwapFilter's coverage is no more than 0.03 below the reference; inferior if the upper bound is < −0.02; otherwise inconclusive. The reference is the within-order control, not the Teacher.

## Main observations

Test three-seed means: within-order control A=60.94%, B_pos=0.25605, F_flip=36.10%; SwapFilter 64.16%, 0.04552, 14.17%. Relative to the control, SwapFilter raises A by 3.22 points and lowers B_pos by 21.05 points and F_flip by 21.93 points; none of these paired 95% intervals crosses zero. Compared seed by seed, SwapFilter always has higher A and lower B_pos and F_flip.

On A and F_flip the within-order control is close to the random same-size control and does not reproduce the large improvement of the original stratified control. This is consistent with the concern that the original confidence measure encodes order consistency, but it does not prove a unique causal mechanism.

SwapFilter's matched-agreement verdicts against the within-order control: val matched; test matched; ood matched.

## Limits of interpretation

The within-order confidence measures only how certain each single prediction is and does not guarantee full control of true difficulty. Label correctness, tie share and content composition may still differ, so the difference cannot be attributed entirely to order consistency itself.

## Files and reproduction

- [Per-seed metrics (CSV)](e3_within_confidence_three_seed_summary.csv)
- [Means, SDs, paired intervals and per-seed metrics (JSON)](e3_within_confidence_three_seed_summary.json)
- [Verification manifest of the VM outputs](e3_within_confidence_verification.json)
- [Verification and analysis code](../experiments/e3_within_order_control/)
- [Selection diagnostics (seeds 0–2)](e3_within_confidence_seed2.md)

Per-presentation predictions, training data and model weights are not committed to GitHub; the saved runs are published as release assets (see the repository README). Reproduce (repository root, CPU only):

```bash
bash scripts/download_artifacts.sh runs
PYTHONPATH=src uv run python experiments/e3_within_order_control/analyze.py
```
