# Table 4. Matched agreement with the Teacher

Student minus Teacher. A½ scores a TIE verdict ½; the 90% CI is the 5th–95th percentile of paired prompt-bootstrap draws. Matched: lower end > −0.02 and coverage at most 0.03 below the Teacher's; inferior: upper end < −0.02; otherwise inconclusive. Frontier: matched and Δ absolute bias 95% CI below 0.

| Split | Student | Δ A½ | 90% CI | Δ coverage | Verdict | Δ absolute B_pos [95% CI] | Below Teacher |
| --- | --- | --- | --- | --- | --- | --- | --- |
| VAL | Soft-T1 | -0.0140 | [-0.0226, -0.0058] | +0.0742 | inconclusive | +0.0443 [+0.0263, +0.0632] | no |
| VAL | Soft-T2 | -0.0121 | [-0.0206, -0.0040] | +0.0731 | inconclusive | +0.0437 [+0.0258, +0.0621] | no |
| VAL | Soft-T4 | -0.0112 | [-0.0195, -0.0033] | +0.0739 | matched | +0.0469 [+0.0290, +0.0651] | no |
| VAL | SwapFilter | +0.0135 | [+0.0033, +0.0229] | +0.1021 | matched | -0.1692 [-0.1904, -0.1484] | yes |
| VAL | Random control | -0.0128 | [-0.0212, -0.0046] | +0.0713 | inconclusive | -0.0076 [-0.0256, +0.0112] | no |
| VAL | Stratified control | +0.0131 | [+0.0034, +0.0225] | +0.0801 | matched | -0.1574 [-0.1779, -0.1374] | yes |
| VAL | Text | -0.0167 | [-0.0255, -0.0084] | +0.0814 | inconclusive | +0.0513 [+0.0330, +0.0701] | no |
| TEST | Soft-T1 | -0.0267 | [-0.0330, -0.0205] | +0.0879 | inferior | +0.0579 [+0.0455, +0.0704] | no |
| TEST | Soft-T2 | -0.0243 | [-0.0305, -0.0183] | +0.0863 | inconclusive | +0.0588 [+0.0466, +0.0714] | no |
| TEST | Soft-T4 | -0.0229 | [-0.0289, -0.0170] | +0.0865 | inconclusive | +0.0568 [+0.0447, +0.0691] | no |
| TEST | SwapFilter | +0.0031 | [-0.0038, +0.0102] | +0.1140 | matched | -0.1758 [-0.1906, -0.1618] | yes |
| TEST | Random control | -0.0226 | [-0.0288, -0.0166] | +0.0867 | inconclusive | +0.0086 [-0.0040, +0.0211] | no |
| TEST | Stratified control | +0.0051 | [-0.0019, +0.0121] | +0.0918 | matched | -0.1593 [-0.1733, -0.1462] | yes |
| TEST | Text | -0.0295 | [-0.0357, -0.0236] | +0.0948 | inferior | +0.0664 [+0.0536, +0.0791] | no |
| OOD | Soft-T1 | -0.0335 | [-0.0568, -0.0136] | +0.0861 | inconclusive | +0.0460 [+0.0038, +0.0874] | no |
| OOD | Soft-T2 | -0.0315 | [-0.0546, -0.0105] | +0.0806 | inconclusive | +0.0430 [+0.0033, +0.0820] | no |
| OOD | Soft-T4 | -0.0260 | [-0.0483, -0.0054] | +0.0802 | inconclusive | +0.0489 [+0.0084, +0.0880] | no |
| OOD | SwapFilter | -0.0150 | [-0.0396, +0.0079] | +0.1429 | inconclusive | -0.0560 [-0.1101, -0.0022] | no |
| OOD | Random control | -0.0388 | [-0.0618, -0.0175] | +0.0810 | inconclusive | +0.0011 [-0.0428, +0.0443] | no |
| OOD | Stratified control | -0.0164 | [-0.0418, +0.0072] | +0.1048 | inconclusive | -0.0771 [-0.1253, -0.0280] | no |
| OOD | Text | -0.0376 | [-0.0612, -0.0159] | +0.0960 | inconclusive | +0.0405 [-0.0032, +0.0847] | no |
