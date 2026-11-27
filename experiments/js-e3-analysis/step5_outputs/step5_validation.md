# Step 5 validation

All 66 aligned evaluation units passed the cross-checks. Seed summaries were verified against saved point metrics. Temperature and filtering contrasts were verified against Step 2. Confidence interactions were checked against bin effects. Frozen and post-hoc eligibility flags were checked against their saved statistics. The bundle uses saved bootstrap intervals.

Val-only selection: T*=4. Table row counts: 8, 36, 45, 21, 84.

## Figure inputs

| Figure | Saved statistics |
| --- | --- |
| fig1_temperature_bias.png | h2_temperature_summary.csv |
| fig2_temperature_agreement.png | h2_temperature_summary.csv; h2_temperature_selection.csv |
| fig3_agreement_bias_frontier.png | step4_frontier.csv; seed_summary.csv |
| fig4_decisive_coverage.png | step4_matched_primary.csv |
| fig5_h3_filtering_effects.png | h3_comparisons.csv |
| fig6_h2_confidence_interaction.png | h2_interactions.csv |

Plot axes label rates as percentages and contrast differences as percentage points. CSVs and Markdown tables use original fractional units. Temperature and coverage bars are student sample SDs. Effect bars are paired 95% prompt-bootstrap confidence intervals. Teacher has no error bar.

## Input SHA-256

| Source CSV | SHA-256 |
| --- | --- |
| completeness.csv | 71cd1dd047235bfde31465fcd78cc1d1031cc9d9c559b6f3472df66f391f01a1 |
| baseline_inventory.csv | 05e9e83b64a63c927f64d9c3a7f3ab260bb684efc13ab27733f284b5d134a979 |
| alignment_summary.csv | ba9a517787b2431ecba3d2ba13f0876983f2f8b8e1e5c0a387f2973d78588816 |
| metrics_long.csv | 2d440c27b995649f4656278c107be9834eff02ed4d5c32db5c2239240e5d88e5 |
| seed_summary.csv | da89bfd7bb7e06c77c3e4b137dc99c8fa8eae1aced046929453dcbb93a5fb3f7 |
| paired_comparisons.csv | d5db6e9afed9ff4d4c03dbc23ad25cf3a2d7a97c51c36aae11283929d4939d5b |
| h2_temperature_selection.csv | 86d6fdd78773c3fb5b7bd0c598ce92ff02d1cbb45be197c9bab583c76abdbac1 |
| h2_temperature_summary.csv | cca7fa7be1d59548b4e6d3ee72e0437a8176c5ae491ec89166f422799ed7d8c7 |
| h2_confidence_bins.csv | 7259b7a0e520bace855ac2ef92c919288e49cc3e0f0ebab1423ff7f3b2b3c007 |
| h2_interactions.csv | f249ae4da1cda4c2701553ebe8a1530cb7fd565cc1ebee0d10c0ccbb2235b457 |
| h3_comparisons.csv | e0f83dae3f30584a041acc4ea6afb08337e4195eb336cede6d674cc2b8307d7f |
| step4_matched_primary.csv | 41c67a3491e8809617f32420250cd7dac6741547fbdf095a0c5a91a467b09793 |
| step4_sensitivity.csv | f2ca4427c7860b7dbd094a3a1bce0c75f365eede8471f0f9ebc4681c2a3354f7 |
| step4_frontier.csv | 3bb5960a69c1f23f9c5559d429f26f3995e1368a4cae66b4aa4a8682fd7a8e02 |
