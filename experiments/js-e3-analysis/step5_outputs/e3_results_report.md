# E3 results: Position bias across distillation recipes

## 1. Experimental setup and evaluation protocol

E3 compares three temperatures for soft distillation, SwapFilter, a size-matched random control, and a size- and difficulty-matched stratified control. The E1 Text students provide the full-pool hard-label baseline. Each student recipe has three training seeds. The Qwen2.5-7B-Instruct Teacher is a single reference. The students use the Qwen2.5-1.5B-Instruct base.

The frozen Arena Val and Test sets contain 3251 and 6781 pairs. MT-Bench OOD contains 910 pairs and serves as supporting evidence. Each pair appears in both orders. Greedy verdicts define the primary evaluation. Signed B_pos measures first-minus-second selection imbalance within valid pairs, with ties contributing zero to the numerator. F_flip is secondary and measures choice reversals on pairs decisive in both orders. Agreement A measures agreement with decisive human labels. Decisive coverage is the fraction of all pairs with decisive predictions in both orders.

## 2. Completeness and reproducibility

All 54 E3 recipe–seed–split units and 12 E1 baseline units passed Step 1 checks. The 66 units aligned within split by pair, prompt, order, and human label. Step 5 cross-checks saved metrics and contrasts against the earlier tables. The figures use those checked values. [Recipe table](table1_recipe_comparison.md) · [Validation manifest](step5_validation.md)

## 3. H2 — Soft temperature results

Mean Val Agreement was T=1 0.6271, T=2 0.6289, T=4 0.6299, so the predeclared maximum-agreement rule selected **T*=4**. On Test, Soft-T4 minus Text gave Δ B_pos -0.0096 [-0.0149, -0.0043] and Δ A +0.0040 [+0.0013, +0.0069]. Brackets are paired 95% prompt-bootstrap CIs.

Signed bias was nonmonotonic across the three temperatures on each split. Test bias improvements versus Text were small and varied across training seeds. The number of seeds with lower signed bias was 2/3, 2/3, and 2/3 at T=1, T=2, and T=4, respectively. Test and OOD were held out of temperature selection. [Temperature table](table2_temperature.md) · [Bias figure](fig1_temperature_bias.png) · [Agreement figure](fig2_temperature_agreement.png)

## 4. H2 — Teacher confidence interaction

The frozen definition averages each pair's restricted Teacher probabilities in content space across orders, then takes the maximum. The saved Val thresholds were applied to all splits. The interaction is the Low-bin Soft-minus-Text effect minus the High-bin equivalent.

On Test, the B_pos interaction was -0.0094 [-0.0209, +0.0027] and the Agreement interaction was -0.0069 [-0.0129, -0.0005]. The bias interval includes zero. The Test Agreement gain was smaller in Low than High for the saved seeds. Both OOD interaction intervals include zero, and the Val interaction is descriptive because Val selected T*. [Interaction figure](fig6_h2_confidence_interaction.png)

## 5. H3 — SwapFilter and controls

On Test, SwapFilter had B_pos 0.0455, compared with 0.2877 for Text and 0.2299 for Random Control. The paired contrasts show substantial bias reductions relative to both. The incremental advantage over Stratified Control was smaller.

| Test reference | Δ signed B_pos [95% CI] | Δ F_flip [95% CI] | Δ A½ [95% CI] |
| --- | --- | --- | --- |
| Text | -0.2422 [-0.2556, -0.2289] | -0.2580 [-0.2686, -0.2476] | +0.0326 [+0.0264, +0.0387] |
| Random control | -0.1844 [-0.1975, -0.1715] | -0.2256 [-0.2359, -0.2159] | +0.0257 [+0.0199, +0.0314] |
| Stratified control | -0.0165 [-0.0228, -0.0099] | -0.0236 [-0.0293, -0.0178] | -0.0020 [-0.0053, +0.0012] |

Matched agreement for SwapFilter against each control (Δ A½ with its paired 90% CI and the coverage difference):

| Split | Reference | Δ A½ | 90% CI | Δ coverage | Verdict |
| --- | --- | --- | --- | --- | --- |
| VAL | Text | +0.0301 | [+0.0229, +0.0375] | +0.0207 | matched |
| VAL | Random control | +0.0262 | [+0.0192, +0.0333] | +0.0309 | matched |
| VAL | Stratified control | +0.0004 | [-0.0032, +0.0042] | +0.0220 | matched |
| TEST | Text | +0.0326 | [+0.0273, +0.0377] | +0.0192 | matched |
| TEST | Random control | +0.0257 | [+0.0209, +0.0306] | +0.0273 | matched |
| TEST | Stratified control | -0.0020 | [-0.0048, +0.0007] | +0.0222 | matched |
| OOD | Text | +0.0226 | [+0.0083, +0.0376] | +0.0469 | matched |
| OOD | Random control | +0.0238 | [+0.0118, +0.0360] | +0.0619 | matched |
| OOD | Stratified control | +0.0014 | [-0.0073, +0.0101] | +0.0381 | matched |

SwapFilter is matched to every control on every split. The stratified control matches on content-aligned confidence and response-length gap. Content-aligned confidence decreases when two confident presentation orders favor different answers, so it partly encodes swap consistency. The within-order confidence control that separates the two is reported in `reports/e3_within_confidence_three_seed.md`. [Full filtering table](table3_filtering.md) · [Filtering effects figure](fig5_h3_filtering_effects.png)

## 6. Matched agreement with the Teacher and frontier

Agreement is scored as A½: a verdict picking the human winner scores 1, a TIE ½, any other verdict 0. A student is matched to the Teacher when the paired 90% interval of Δ A½ lies above −0.02 and its decisive coverage is at most 0.03 below the Teacher's; inferior when the interval lies below −0.02; otherwise inconclusive. A student is below the Teacher when it is matched and the paired 95% interval of Δ absolute B_pos lies below zero.

| Split | Soft-T1 | Soft-T2 | Soft-T4 | SwapFilter | Random control | Stratified control | Text |
| --- | --- | --- | --- | --- | --- | --- | --- |
| VAL | inconclusive | inconclusive | matched | matched | inconclusive | matched | inconclusive |
| TEST | inferior | inconclusive | inconclusive | matched | inconclusive | matched | inferior |
| OOD | inconclusive | inconclusive | inconclusive | inconclusive | inconclusive | inconclusive | inconclusive |

Below the Teacher on Test: SwapFilter, Stratified control. On Val: SwapFilter, Stratified control. On OOD no student is resolved: MT-Bench has 80 prompt clusters, and every interval contains the margin. [Matching table](table4_matched_agreement.md) · [Agreement figure](fig4_matched_agreement.png) · [Frontier figure](fig3_agreement_bias_frontier.png)

## 7. Robustness checks

The same rule is re-applied with the Teacher's ties neutralised in two ways (forced A/B choice; Teacher-decisive pairs only) and with bias measured as B_cond.

| Check | Matched on Test | Matched with lower bias on Test |
| --- | --- | --- |
| Teacher forced A/B | SwapFilter, Stratified control | SwapFilter, Stratified control |
| Teacher-decisive subset | SwapFilter, Stratified control | SwapFilter, Stratified control |
| Conditional bias | SwapFilter, Stratified control | SwapFilter, Stratified control |

Teacher forcing uses the saved within-order A/B argmax, with A used for exact ties. The tie-break affected 39 Val, 124 Test, and 10 OOD presentations. The Teacher-decisive analysis holds the selected pair subset identical across models. B_cond excludes ties within valid pairs and divides first-minus-second counts by the decisive presentation count. [Robustness table](table5_robustness.md)

## 8. Seed variability and statistical uncertainty

Means and sample SDs describe three trained student runs. The single Teacher reference has no seed SD. Paired percentile intervals use 2,000 prompt-cluster draws shared across aligned models and observed seeds. They quantify prompt-sampling uncertainty conditional on those runs and do not automatically cover training-seed uncertainty. Intervals are per comparison without multiplicity adjustment.

## 9. Limitations and interpretation

The comparison uses one model family, one fixed prompting protocol, three student seeds, and one Teacher run. E1 run metadata omits backend, maximum model length, pair limit, bootstrap count, and the frozen-input hash; exact prediction alignment was verified. The H2 confidence bins use the content-space maximum after averaging the two orders' restricted Teacher probabilities.

## 10. E3 conclusion

Val selected T=4. Soft-temperature changes in Test position bias were modest and seed-dependent. SwapFilter reduced position bias and order inconsistency substantially versus Text and the size-matched random control at matched agreement, with smaller differences versus the stratified control. Against the Teacher, SwapFilter, Stratified control matched its agreement with lower absolute bias on Test and Val; OOD was inconclusive.
