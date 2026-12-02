# Table 5. Robustness checks

The same rule with the Teacher's ties neutralised in two ways, and with bias measured as B_cond. Brackets are paired 95% prompt-bootstrap CIs for absolute bias differences.

| Split | Student | Δ A½ | 90% CI | Δ coverage | Check | Bias metric | Δ absolute bias [95% CI] | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| VAL | Soft-T1 | -0.0120 | [-0.0209, -0.0037] | -0.0279 | Teacher forced A/B | B_pos | +0.0203 [+0.0018, +0.0399] | inconclusive |
| VAL | Soft-T2 | -0.0101 | [-0.0190, -0.0020] | -0.0290 | Teacher forced A/B | B_pos | +0.0197 [+0.0013, +0.0387] | matched |
| VAL | Soft-T4 | -0.0092 | [-0.0178, -0.0012] | -0.0282 | Teacher forced A/B | B_pos | +0.0229 [+0.0041, +0.0417] | matched |
| VAL | SwapFilter | +0.0155 | [+0.0052, +0.0250] | +0.0000 | Teacher forced A/B | B_pos | -0.1932 [-0.2150, -0.1712] | matched |
| VAL | Random control | -0.0108 | [-0.0196, -0.0026] | -0.0309 | Teacher forced A/B | B_pos | -0.0316 [-0.0497, -0.0129] | abstains_more |
| VAL | Stratified control | +0.0151 | [+0.0052, +0.0245] | -0.0220 | Teacher forced A/B | B_pos | -0.1814 [-0.2025, -0.1609] | matched |
| VAL | Text | -0.0147 | [-0.0236, -0.0062] | -0.0207 | Teacher forced A/B | B_pos | +0.0273 [+0.0087, +0.0469] | inconclusive |
| VAL | Soft-T1 | -0.0161 | [-0.0253, -0.0076] | -0.0140 | Teacher-decisive subset | B_pos | +0.0279 [+0.0095, +0.0458] | inconclusive |
| VAL | Soft-T2 | -0.0140 | [-0.0229, -0.0057] | -0.0150 | Teacher-decisive subset | B_pos | +0.0275 [+0.0093, +0.0457] | inconclusive |
| VAL | Soft-T4 | -0.0120 | [-0.0209, -0.0036] | -0.0146 | Teacher-decisive subset | B_pos | +0.0301 [+0.0123, +0.0485] | inconclusive |
| VAL | SwapFilter | +0.0102 | [+0.0001, +0.0201] | +0.0000 | Teacher-decisive subset | B_pos | -0.1721 [-0.1936, -0.1489] | matched |
| VAL | Random control | -0.0147 | [-0.0236, -0.0061] | -0.0164 | Teacher-decisive subset | B_pos | -0.0187 [-0.0373, -0.0006] | inconclusive |
| VAL | Stratified control | +0.0097 | [+0.0003, +0.0190] | -0.0120 | Teacher-decisive subset | B_pos | -0.1586 [-0.1795, -0.1374] | matched |
| VAL | Text | -0.0182 | [-0.0273, -0.0094] | -0.0090 | Teacher-decisive subset | B_pos | +0.0343 [+0.0158, +0.0528] | inconclusive |
| VAL | Soft-T1 | -0.0140 | [-0.0226, -0.0058] | +0.0742 | Conditional bias | B_cond | +0.0347 [+0.0162, +0.0544] | inconclusive |
| VAL | Soft-T2 | -0.0121 | [-0.0206, -0.0040] | +0.0731 | Conditional bias | B_cond | +0.0343 [+0.0159, +0.0533] | inconclusive |
| VAL | Soft-T4 | -0.0112 | [-0.0195, -0.0033] | +0.0739 | Conditional bias | B_cond | +0.0374 [+0.0188, +0.0563] | matched |
| VAL | SwapFilter | +0.0135 | [+0.0033, +0.0229] | +0.1021 | Conditional bias | B_cond | -0.1832 [-0.2057, -0.1614] | matched |
| VAL | Random control | -0.0128 | [-0.0212, -0.0046] | +0.0713 | Conditional bias | B_cond | -0.0177 [-0.0364, +0.0016] | inconclusive |
| VAL | Stratified control | +0.0131 | [+0.0034, +0.0225] | +0.0801 | Conditional bias | B_cond | -0.1707 [-0.1922, -0.1495] | matched |
| VAL | Text | -0.0167 | [-0.0255, -0.0084] | +0.0814 | Conditional bias | B_cond | +0.0409 [+0.0224, +0.0605] | inconclusive |
| TEST | Soft-T1 | -0.0255 | [-0.0318, -0.0191] | -0.0261 | Teacher forced A/B | B_pos | +0.0280 [+0.0150, +0.0410] | inconclusive |
| TEST | Soft-T2 | -0.0232 | [-0.0294, -0.0170] | -0.0277 | Teacher forced A/B | B_pos | +0.0289 [+0.0159, +0.0422] | inconclusive |
| TEST | Soft-T4 | -0.0218 | [-0.0279, -0.0157] | -0.0275 | Teacher forced A/B | B_pos | +0.0269 [+0.0136, +0.0398] | inconclusive |
| TEST | SwapFilter | +0.0042 | [-0.0029, +0.0115] | +0.0000 | Teacher forced A/B | B_pos | -0.2058 [-0.2215, -0.1913] | matched |
| TEST | Random control | -0.0215 | [-0.0278, -0.0152] | -0.0273 | Teacher forced A/B | B_pos | -0.0214 [-0.0343, -0.0083] | inconclusive |
| TEST | Stratified control | +0.0062 | [-0.0008, +0.0136] | -0.0222 | Teacher forced A/B | B_pos | -0.1893 [-0.2040, -0.1754] | matched |
| TEST | Text | -0.0283 | [-0.0347, -0.0221] | -0.0192 | Teacher forced A/B | B_pos | +0.0364 [+0.0233, +0.0496] | inferior |
| TEST | Soft-T1 | -0.0307 | [-0.0376, -0.0239] | -0.0120 | Teacher-decisive subset | B_pos | +0.0414 [+0.0278, +0.0557] | inferior |
| TEST | Soft-T2 | -0.0277 | [-0.0345, -0.0211] | -0.0130 | Teacher-decisive subset | B_pos | +0.0411 [+0.0279, +0.0551] | inferior |
| TEST | Soft-T4 | -0.0264 | [-0.0333, -0.0199] | -0.0128 | Teacher-decisive subset | B_pos | +0.0385 [+0.0250, +0.0523] | inconclusive |
| TEST | SwapFilter | -0.0042 | [-0.0122, +0.0034] | +0.0000 | Teacher-decisive subset | B_pos | -0.1764 [-0.1921, -0.1602] | matched |
| TEST | Random control | -0.0272 | [-0.0340, -0.0208] | -0.0139 | Teacher-decisive subset | B_pos | -0.0056 [-0.0190, +0.0088] | inferior |
| TEST | Stratified control | -0.0020 | [-0.0096, +0.0055] | -0.0107 | Teacher-decisive subset | B_pos | -0.1607 [-0.1756, -0.1459] | matched |
| TEST | Text | -0.0333 | [-0.0403, -0.0266] | -0.0082 | Teacher-decisive subset | B_pos | +0.0485 [+0.0345, +0.0630] | inferior |
| TEST | Soft-T1 | -0.0267 | [-0.0330, -0.0205] | +0.0879 | Conditional bias | B_cond | +0.0469 [+0.0341, +0.0602] | inferior |
| TEST | Soft-T2 | -0.0243 | [-0.0305, -0.0183] | +0.0863 | Conditional bias | B_cond | +0.0481 [+0.0354, +0.0611] | inconclusive |
| TEST | Soft-T4 | -0.0229 | [-0.0289, -0.0170] | +0.0865 | Conditional bias | B_cond | +0.0461 [+0.0335, +0.0591] | inconclusive |
| TEST | SwapFilter | +0.0031 | [-0.0038, +0.0102] | +0.1140 | Conditional bias | B_cond | -0.1912 [-0.2063, -0.1764] | matched |
| TEST | Random control | -0.0226 | [-0.0288, -0.0166] | +0.0867 | Conditional bias | B_cond | -0.0031 [-0.0161, +0.0102] | inconclusive |
| TEST | Stratified control | +0.0051 | [-0.0019, +0.0121] | +0.0918 | Conditional bias | B_cond | -0.1740 [-0.1886, -0.1601] | matched |
| TEST | Text | -0.0295 | [-0.0357, -0.0236] | +0.0948 | Conditional bias | B_cond | +0.0544 [+0.0411, +0.0677] | inferior |
| OOD | Soft-T1 | -0.0372 | [-0.0601, -0.0168] | -0.0568 | Teacher forced A/B | B_pos | -0.0112 [-0.0521, +0.0295] | abstains_more |
| OOD | Soft-T2 | -0.0352 | [-0.0575, -0.0142] | -0.0623 | Teacher forced A/B | B_pos | -0.0141 [-0.0518, +0.0238] | abstains_more |
| OOD | Soft-T4 | -0.0296 | [-0.0514, -0.0091] | -0.0626 | Teacher forced A/B | B_pos | -0.0082 [-0.0457, +0.0303] | abstains_more |
| OOD | SwapFilter | -0.0187 | [-0.0428, +0.0039] | +0.0000 | Teacher forced A/B | B_pos | -0.1132 [-0.1652, -0.0621] | inconclusive |
| OOD | Random control | -0.0425 | [-0.0655, -0.0212] | -0.0619 | Teacher forced A/B | B_pos | -0.0560 [-0.1012, -0.0131] | abstains_more |
| OOD | Stratified control | -0.0200 | [-0.0447, +0.0037] | -0.0381 | Teacher forced A/B | B_pos | -0.1342 [-0.1819, -0.0861] | abstains_more |
| OOD | Text | -0.0413 | [-0.0649, -0.0192] | -0.0469 | Teacher forced A/B | B_pos | -0.0167 [-0.0600, +0.0272] | abstains_more |
| OOD | Soft-T1 | -0.0316 | [-0.0515, -0.0133] | -0.0218 | Teacher-decisive subset | B_pos | +0.0248 [-0.0154, +0.0669] | inconclusive |
| OOD | Soft-T2 | -0.0312 | [-0.0510, -0.0123] | -0.0286 | Teacher-decisive subset | B_pos | +0.0197 [-0.0183, +0.0582] | inconclusive |
| OOD | Soft-T4 | -0.0249 | [-0.0445, -0.0068] | -0.0299 | Teacher-decisive subset | B_pos | +0.0229 [-0.0148, +0.0620] | inconclusive |
| OOD | SwapFilter | -0.0186 | [-0.0415, +0.0028] | +0.0000 | Teacher-decisive subset | B_pos | -0.0808 [-0.1324, -0.0307] | inconclusive |
| OOD | Random control | -0.0358 | [-0.0571, -0.0162] | -0.0338 | Teacher-decisive subset | B_pos | -0.0209 [-0.0666, +0.0239] | abstains_more |
| OOD | Stratified control | -0.0181 | [-0.0418, +0.0038] | -0.0145 | Teacher-decisive subset | B_pos | -0.0827 [-0.1296, -0.0343] | inconclusive |
| OOD | Text | -0.0360 | [-0.0565, -0.0160] | -0.0188 | Teacher-decisive subset | B_pos | +0.0130 [-0.0299, +0.0573] | inconclusive |
| OOD | Soft-T1 | -0.0335 | [-0.0568, -0.0136] | +0.0861 | Conditional bias | B_cond | +0.0397 [-0.0046, +0.0852] | inconclusive |
| OOD | Soft-T2 | -0.0315 | [-0.0546, -0.0105] | +0.0806 | Conditional bias | B_cond | +0.0371 [-0.0051, +0.0802] | inconclusive |
| OOD | Soft-T4 | -0.0260 | [-0.0483, -0.0054] | +0.0802 | Conditional bias | B_cond | +0.0432 [+0.0010, +0.0863] | inconclusive |
| OOD | SwapFilter | -0.0150 | [-0.0396, +0.0079] | +0.1429 | Conditional bias | B_cond | -0.0704 [-0.1270, -0.0140] | inconclusive |
| OOD | Random control | -0.0388 | [-0.0618, -0.0175] | +0.0810 | Conditional bias | B_cond | -0.0068 [-0.0536, +0.0401] | inconclusive |
| OOD | Stratified control | -0.0164 | [-0.0418, +0.0072] | +0.1048 | Conditional bias | B_cond | -0.0898 [-0.1411, -0.0372] | inconclusive |
| OOD | Text | -0.0376 | [-0.0612, -0.0159] | +0.0960 | Conditional bias | B_cond | +0.0326 [-0.0132, +0.0801] | inconclusive |
