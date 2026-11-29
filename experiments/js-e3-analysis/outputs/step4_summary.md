# E3 Step 4 matched agreement and sensitivity

2,000 paired prompt-cluster draws per split and analysis. RNG seed 0. Seed means weight seeds 0–2 equally against a single Teacher reference. Bootstrap intervals describe prompt-sampling uncertainty conditional on the saved runs. Sample SDs describe variability across those runs.

## Frozen primary comparison

Agreement passes when the 5th percentile of the paired student-minus-Teacher agreement difference is strictly greater than −0.02. Coverage passes when the absolute decisive-pair coverage gap is at most 0.03. A formal bias improvement requires a match and a paired 95% absolute-bias interval entirely below zero.

| Split | Student | Δ Agreement | Agreement lower 90% endpoint | Δ Coverage | Match | Formal bias improvement |
| --- | --- | ---: | ---: | ---: | --- | --- |
| val | soft-t1 | +0.0076 | -0.0014 | +0.0742 | not_matched | no |
| val | soft-t2 | +0.0094 | +0.0003 | +0.0731 | not_matched | no |
| val | soft-t4 | +0.0104 | +0.0012 | +0.0739 | not_matched | no |
| val | swapfilter | +0.0436 | +0.0331 | +0.1021 | not_matched | no |
| val | rand-swapsize | +0.0079 | -0.0009 | +0.0713 | not_matched | no |
| val | strat-swapsize | +0.0360 | +0.0259 | +0.0801 | not_matched | no |
| val | text | +0.0069 | -0.0023 | +0.0814 | not_matched | no |
| test | soft-t1 | -0.0020 | -0.0088 | +0.0879 | not_matched | no |
| test | soft-t2 | -0.0002 | -0.0068 | +0.0863 | not_matched | no |
| test | soft-t4 | +0.0013 | -0.0054 | +0.0865 | not_matched | no |
| test | swapfilter | +0.0356 | +0.0280 | +0.1140 | not_matched | no |
| test | rand-swapsize | +0.0017 | -0.0050 | +0.0867 | not_matched | no |
| test | strat-swapsize | +0.0306 | +0.0234 | +0.0918 | not_matched | no |
| test | text | -0.0028 | -0.0094 | +0.0948 | not_matched | no |
| ood | soft-t1 | -0.0127 | -0.0369 | +0.0861 | not_matched | no |
| ood | soft-t2 | -0.0122 | -0.0361 | +0.0806 | not_matched | no |
| ood | soft-t4 | -0.0070 | -0.0305 | +0.0802 | not_matched | no |
| ood | swapfilter | +0.0138 | -0.0128 | +0.1429 | not_matched | no |
| ood | rand-swapsize | -0.0208 | -0.0460 | +0.0810 | not_matched | no |
| ood | strat-swapsize | +0.0073 | -0.0188 | +0.1048 | not_matched | no |
| ood | text | -0.0143 | -0.0386 | +0.0960 | not_matched | no |

## Post-hoc sensitivity

| Split | Variant | Matched E3 recipes | Matched E3 with lower bias supported | Text match |
| --- | --- | --- | --- | --- |
| val | one_sided_coverage | soft-t1, soft-t2, soft-t4, swapfilter, rand-swapsize, strat-swapsize | swapfilter, strat-swapsize | matched |
| val | teacher_forced_ab | swapfilter, strat-swapsize | swapfilter, strat-swapsize | not_matched |
| val | teacher_decisive_subset | swapfilter, strat-swapsize | swapfilter, strat-swapsize | not_matched |
| val | B_cond | None | None | not_matched |
| test | one_sided_coverage | soft-t1, soft-t2, soft-t4, swapfilter, rand-swapsize, strat-swapsize | swapfilter, strat-swapsize | matched |
| test | teacher_forced_ab | swapfilter, strat-swapsize | swapfilter, strat-swapsize | not_matched |
| test | teacher_decisive_subset | swapfilter, strat-swapsize | swapfilter, strat-swapsize | not_matched |
| test | B_cond | None | None | not_matched |
| ood | one_sided_coverage | swapfilter, strat-swapsize | swapfilter, strat-swapsize | not_matched |
| ood | teacher_forced_ab | None | None | not_matched |
| ood | teacher_decisive_subset | None | None | not_matched |
| ood | B_cond | None | None | not_matched |

- One-sided coverage keeps the full predictions and applies only a student coverage floor of Teacher coverage minus 0.03.
- Forced A/B reconstructs Teacher verdicts from the saved per-presentation log-probabilities. Exact ties choose A by first argmax. Student verdicts stay greedy.
- The Teacher-decisive subset uses original greedy Teacher predictions to select pairs decisive in both orders. All models use precisely that subset.
- B_cond excludes ties within valid pairs. A pair with either INVALID order is excluded, as in primary B_pos. The denominator is the first plus second presentation count in those valid pairs.

- val forced A/B used 39 exact A/B score ties.
- val Teacher-decisive subset retained 2,919 pairs across 2,699 prompts.
- test forced A/B used 124 exact A/B score ties.
- test Teacher-decisive subset retained 6,008 pairs across 5,552 prompts.
- ood forced A/B used 10 exact A/B score ties.
- ood Teacher-decisive subset retained 780 pairs across 80 prompts.

## Descriptive frontier and limitations

- val pointwise nondominated recipes or references: swapfilter.
- test pointwise nondominated recipes or references: swapfilter.
- ood pointwise nondominated recipes or references: swapfilter, strat-swapsize.

Descriptive positions compare point estimates for agreement and mean per-seed absolute bias. Formal eligibility comes exclusively from the frozen table. Student seed rows are retained for inspection. OOD is supporting evidence. Intervals are per comparison without multiplicity adjustment. No Test-based selection or threshold changes were made.

Unavailable input issues: 0. Undefined paired statistics: 0.
