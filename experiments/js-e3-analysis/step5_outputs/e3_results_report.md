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

| Test reference | Δ signed B_pos [95% CI] | Δ F_flip [95% CI] | Δ A [95% CI] |
| --- | --- | --- | --- |
| Text | -0.2422 [-0.2556, -0.2289] | -0.2580 [-0.2686, -0.2476] | +0.0384 [+0.0323, +0.0445] |
| Random control | -0.1844 [-0.1975, -0.1715] | -0.2256 [-0.2359, -0.2159] | +0.0339 [+0.0281, +0.0396] |
| Stratified control | -0.0165 [-0.0228, -0.0099] | -0.0236 [-0.0293, -0.0178] | +0.0051 [+0.0016, +0.0085] |

The original stratified control matches on content-aligned confidence and response-length gap. Content-aligned confidence can decrease when two confident presentation orders favor different answers, so it partly encodes swap consistency. The comparison does not isolate swap consistency as an independent causal mechanism. [Full filtering table](table3_filtering.md) · [Filtering effects figure](fig5_h3_filtering_effects.png)

## 6. Frozen matched agreement and frontier

The rule requires the lower endpoint of the two-sided 90% paired Agreement interval to exceed −0.02 and the absolute decisive-coverage gap to be at most 0.03. Every student and Text failed the coverage condition on every split. All seed means passed the Agreement condition on Val and Test. Some also failed Agreement on OOD.

Test Teacher coverage was 0.8860. Student Test coverage was 8.63 to 11.40 percentage points higher. SwapFilter was descriptively nondominated on Val and Test, with SwapFilter and Stratified Control nondominated on OOD. None qualifies for a formal matched-agreement bias improvement. [Frozen matching table](table4_frozen_matching.md) · [Frontier figure](fig3_agreement_bias_frontier.png) · [Coverage figure](fig4_decisive_coverage.png)

## 7. Post-hoc sensitivity analyses

The four post-hoc checks probe how coverage and ties affect the result. The frozen verdict remains the primary result.

| POST-HOC variant | Matched on Test | Matched with lower bias on Test |
| --- | --- | --- |
| One-sided coverage | Soft-T1, Soft-T2, Soft-T4, SwapFilter, Random control, Stratified control, Text | SwapFilter, Stratified control |
| Teacher forced A/B | SwapFilter, Stratified control | SwapFilter, Stratified control |
| Teacher-decisive subset | SwapFilter, Stratified control | SwapFilter, Stratified control |
| Conditional bias | none | none |

Teacher forcing uses the saved within-order A/B argmax, with A used for exact ties. The tie-break affected 39 Val, 124 Test, and 10 OOD presentations. The Teacher-decisive analysis holds the selected pair subset identical across models. B_cond excludes ties within valid pairs and divides first-minus-second counts by the decisive presentation count. [Sensitivity table](table5_sensitivity.md)

## 8. Seed variability and statistical uncertainty

Means and sample SDs describe three trained student runs. The single Teacher reference has no seed SD. Paired percentile intervals use 2,000 prompt-cluster draws shared across aligned models and observed seeds. They quantify prompt-sampling uncertainty conditional on those runs and do not automatically cover training-seed uncertainty. Intervals are per comparison without multiplicity adjustment.

## 9. Limitations and interpretation

The comparison uses one model family, one fixed prompting protocol, three student seeds, and one Teacher run. Legacy E1 metadata omits backend, maximum model length, pair limit, bootstrap count, and the frozen-input hash. Exact prediction alignment was verified. No separate constructed or evaluated within-order confidence control was verified in Step 3. The shorter wording in decisions.md could imply averaging within-order maxima. The pinned builder and frozen metadata implement the content-space maximum after averaging.

## 10. E3 conclusion

Val selected T=4. Soft-temperature changes in Test position bias were modest and seed-dependent. SwapFilter yielded larger descriptive reductions versus Text and the size-matched random control, and smaller differences versus the original stratified control. The decisive-coverage gap prevented a formal matched-agreement frontier claim.
