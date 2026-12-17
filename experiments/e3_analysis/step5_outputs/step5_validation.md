# Step 5 validation

All 66 aligned evaluation units passed the cross-checks. Seed summaries were verified against saved point metrics. Temperature and filtering contrasts were verified against Step 2. Confidence interactions were checked against bin effects. Matched-agreement verdicts and robustness checks were checked against their saved statistics. The bundle uses saved bootstrap intervals.

Val-only selection: T*=4. Table row counts: 8, 36, 54, 21, 63.

## Figure inputs

| Figure | Saved statistics |
| --- | --- |
| fig1_temperature_bias.png | h2_temperature_summary.csv |
| fig2_temperature_agreement.png | h2_temperature_summary.csv; h2_temperature_selection.csv |
| fig3_agreement_bias_frontier.png | step4_frontier.csv; seed_summary.csv |
| fig4_matched_agreement.png | step4_matched_primary.csv |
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
| seed_summary.csv | 3003ed5b2570449d285683168d4665d6253d9fde654939f8969fa0c9b1cc70d4 |
| paired_comparisons.csv | a16860f2ec49bb9a669bb64837e56948b4d593a034809eb81dbf227ca6324ffc |
| h2_temperature_selection.csv | 86d6fdd78773c3fb5b7bd0c598ce92ff02d1cbb45be197c9bab583c76abdbac1 |
| h2_temperature_summary.csv | cca7fa7be1d59548b4e6d3ee72e0437a8176c5ae491ec89166f422799ed7d8c7 |
| h2_confidence_bins.csv | d894b4f5f9dfac5f5de6004031b6d935aad6a65c5c6bfe917ac0e52d2d45faa6 |
| h2_interactions.csv | f249ae4da1cda4c2701553ebe8a1530cb7fd565cc1ebee0d10c0ccbb2235b457 |
| h3_comparisons.csv | acd2e3f1bcd9a6eb73b744cb48d2a37b37512426989e9f65928443a80a4b4dce |
| step4_matched_primary.csv | 513ebf7c10b7350909fb29254a090938a3d4dc16e32ff5f6c13dd8f56d59569e |
| step4_sensitivity.csv | dfe1f49648bf7c8674f25f357ab7e6dcf6e797070f0faa99b927e41b47faf514 |
| step4_frontier.csv | 161c4f741125199f75286f95eb944e79fbe19b44b594dbe3b09568ea12e486cc |
