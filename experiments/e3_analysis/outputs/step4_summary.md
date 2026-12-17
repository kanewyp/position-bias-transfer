# E3 Step 4 matched agreement with the Teacher

2,000 paired prompt-cluster draws per split and analysis. RNG seed 0. Seed means weight seeds 0–2 equally against a single Teacher reference. Bootstrap intervals describe prompt-sampling uncertainty conditional on the saved runs. Sample SDs describe variability across those runs.

## Matched agreement and frontier

Agreement is A½ (a TIE verdict scores ½). A student is matched when the 5th percentile of the paired student-minus-Teacher ΔA½ exceeds −0.02 and its decisive-pair coverage is at most 0.03 below the Teacher's; inferior when the 95th percentile is below −0.02; otherwise inconclusive. A frontier improvement requires a match and a paired 95% absolute-bias interval entirely below zero.

| Split | Student | Δ A½ | 90% CI | Δ Coverage | Verdict | Frontier improvement |
| --- | --- | ---: | --- | ---: | --- | --- |
| val | soft-t1 | -0.0140 | [-0.0226, -0.0058] | +0.0742 | inconclusive | no |
| val | soft-t2 | -0.0121 | [-0.0206, -0.0040] | +0.0731 | inconclusive | no |
| val | soft-t4 | -0.0112 | [-0.0195, -0.0033] | +0.0739 | matched | no |
| val | swapfilter | +0.0135 | [+0.0033, +0.0229] | +0.1021 | matched | yes |
| val | rand-swapsize | -0.0128 | [-0.0212, -0.0046] | +0.0713 | inconclusive | no |
| val | strat-swapsize | +0.0131 | [+0.0034, +0.0225] | +0.0801 | matched | yes |
| val | text | -0.0167 | [-0.0255, -0.0084] | +0.0814 | inconclusive | no |
| test | soft-t1 | -0.0267 | [-0.0330, -0.0205] | +0.0879 | inferior | no |
| test | soft-t2 | -0.0243 | [-0.0305, -0.0183] | +0.0863 | inconclusive | no |
| test | soft-t4 | -0.0229 | [-0.0289, -0.0170] | +0.0865 | inconclusive | no |
| test | swapfilter | +0.0031 | [-0.0038, +0.0102] | +0.1140 | matched | yes |
| test | rand-swapsize | -0.0226 | [-0.0288, -0.0166] | +0.0867 | inconclusive | no |
| test | strat-swapsize | +0.0051 | [-0.0019, +0.0121] | +0.0918 | matched | yes |
| test | text | -0.0295 | [-0.0357, -0.0236] | +0.0948 | inferior | no |
| ood | soft-t1 | -0.0335 | [-0.0568, -0.0136] | +0.0861 | inconclusive | no |
| ood | soft-t2 | -0.0315 | [-0.0546, -0.0105] | +0.0806 | inconclusive | no |
| ood | soft-t4 | -0.0260 | [-0.0483, -0.0054] | +0.0802 | inconclusive | no |
| ood | swapfilter | -0.0150 | [-0.0396, +0.0079] | +0.1429 | inconclusive | no |
| ood | rand-swapsize | -0.0388 | [-0.0618, -0.0175] | +0.0810 | inconclusive | no |
| ood | strat-swapsize | -0.0164 | [-0.0418, +0.0072] | +0.1048 | inconclusive | no |
| ood | text | -0.0376 | [-0.0612, -0.0159] | +0.0960 | inconclusive | no |

## Robustness checks

| Split | Check | Matched E3 recipes | Matched E3 with lower bias supported | Text |
| --- | --- | --- | --- | --- |
| val | teacher_forced_ab | soft-t2, soft-t4, swapfilter, strat-swapsize | swapfilter, strat-swapsize | inconclusive |
| val | teacher_decisive_subset | swapfilter, strat-swapsize | swapfilter, strat-swapsize | inconclusive |
| val | B_cond | soft-t4, swapfilter, strat-swapsize | swapfilter, strat-swapsize | inconclusive |
| test | teacher_forced_ab | swapfilter, strat-swapsize | swapfilter, strat-swapsize | inferior |
| test | teacher_decisive_subset | swapfilter, strat-swapsize | swapfilter, strat-swapsize | inferior |
| test | B_cond | swapfilter, strat-swapsize | swapfilter, strat-swapsize | inferior |
| ood | teacher_forced_ab | None | None | abstains_more |
| ood | teacher_decisive_subset | None | None | inconclusive |
| ood | B_cond | None | None | inconclusive |

- Forced A/B reconstructs Teacher verdicts from the saved per-presentation log-probabilities, so the Teacher never ties. Exact ties choose A by first argmax. Student verdicts stay greedy.
- The Teacher-decisive subset uses original greedy Teacher predictions to select pairs decisive in both orders. All models use precisely that subset.
- B_cond excludes ties within valid pairs. A pair with either INVALID order is excluded, as in B_pos. The denominator is the first plus second presentation count in those valid pairs.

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

Descriptive positions compare point estimates for agreement and mean per-seed absolute bias. Verdicts come from the matched-agreement table. Student seed rows are retained for inspection. OOD is supporting evidence. Intervals are per comparison without multiplicity adjustment. No Test-based selection was made.

Unavailable input issues: 0. Undefined paired statistics: 0.
