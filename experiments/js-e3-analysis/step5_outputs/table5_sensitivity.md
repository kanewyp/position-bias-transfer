# Table 5. POST-HOC sensitivity checks

Post-hoc variants are separate from frozen eligibility. Brackets are paired 95% prompt-bootstrap CIs for absolute bias differences.

| Split | Student | Δ A | 90% CI lower endpoint | Δ coverage | POST-HOC variant | Bias metric | Δ absolute bias [95% CI] | Match |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| VAL | Soft-T1 | +0.0076 | -0.0014 | +0.0742 | One-sided coverage | B_pos | +0.0443 [+0.0263, +0.0632] | matched |
| VAL | Soft-T2 | +0.0094 | +0.0003 | +0.0731 | One-sided coverage | B_pos | +0.0437 [+0.0258, +0.0621] | matched |
| VAL | Soft-T4 | +0.0104 | +0.0012 | +0.0739 | One-sided coverage | B_pos | +0.0469 [+0.0290, +0.0651] | matched |
| VAL | SwapFilter | +0.0436 | +0.0331 | +0.1021 | One-sided coverage | B_pos | -0.1692 [-0.1904, -0.1484] | matched |
| VAL | Random control | +0.0079 | -0.0009 | +0.0713 | One-sided coverage | B_pos | -0.0076 [-0.0256, +0.0112] | matched |
| VAL | Stratified control | +0.0360 | +0.0259 | +0.0801 | One-sided coverage | B_pos | -0.1574 [-0.1779, -0.1374] | matched |
| VAL | Text | +0.0069 | -0.0023 | +0.0814 | One-sided coverage | B_pos | +0.0513 [+0.0330, +0.0701] | matched |
| VAL | Soft-T1 | -0.0205 | -0.0293 | -0.0279 | Teacher forced A/B | B_pos | +0.0203 [+0.0018, +0.0399] | not_matched |
| VAL | Soft-T2 | -0.0188 | -0.0277 | -0.0290 | Teacher forced A/B | B_pos | +0.0197 [+0.0013, +0.0387] | not_matched |
| VAL | Soft-T4 | -0.0178 | -0.0266 | -0.0282 | Teacher forced A/B | B_pos | +0.0229 [+0.0041, +0.0417] | not_matched |
| VAL | SwapFilter | +0.0155 | +0.0052 | +0.0000 | Teacher forced A/B | B_pos | -0.1932 [-0.2150, -0.1712] | matched |
| VAL | Random control | -0.0202 | -0.0290 | -0.0309 | Teacher forced A/B | B_pos | -0.0316 [-0.0497, -0.0129] | not_matched |
| VAL | Stratified control | +0.0078 | -0.0022 | -0.0220 | Teacher forced A/B | B_pos | -0.1814 [-0.2025, -0.1609] | matched |
| VAL | Text | -0.0213 | -0.0304 | -0.0207 | Teacher forced A/B | B_pos | +0.0273 [+0.0087, +0.0469] | not_matched |
| VAL | Soft-T1 | -0.0200 | -0.0291 | -0.0140 | Teacher-decisive subset | B_pos | +0.0279 [+0.0095, +0.0458] | not_matched |
| VAL | Soft-T2 | -0.0181 | -0.0273 | -0.0150 | Teacher-decisive subset | B_pos | +0.0275 [+0.0093, +0.0457] | not_matched |
| VAL | Soft-T4 | -0.0160 | -0.0250 | -0.0146 | Teacher-decisive subset | B_pos | +0.0301 [+0.0123, +0.0485] | not_matched |
| VAL | SwapFilter | +0.0102 | +0.0001 | +0.0000 | Teacher-decisive subset | B_pos | -0.1721 [-0.1936, -0.1489] | matched |
| VAL | Random control | -0.0194 | -0.0284 | -0.0164 | Teacher-decisive subset | B_pos | -0.0187 [-0.0373, -0.0006] | not_matched |
| VAL | Stratified control | +0.0061 | -0.0036 | -0.0120 | Teacher-decisive subset | B_pos | -0.1586 [-0.1795, -0.1374] | matched |
| VAL | Text | -0.0210 | -0.0300 | -0.0090 | Teacher-decisive subset | B_pos | +0.0343 [+0.0158, +0.0528] | not_matched |
| VAL | Soft-T1 | +0.0076 | -0.0014 | +0.0742 | Conditional bias | B_cond | +0.0347 [+0.0162, +0.0544] | not_matched |
| VAL | Soft-T2 | +0.0094 | +0.0003 | +0.0731 | Conditional bias | B_cond | +0.0343 [+0.0159, +0.0533] | not_matched |
| VAL | Soft-T4 | +0.0104 | +0.0012 | +0.0739 | Conditional bias | B_cond | +0.0374 [+0.0188, +0.0563] | not_matched |
| VAL | SwapFilter | +0.0436 | +0.0331 | +0.1021 | Conditional bias | B_cond | -0.1832 [-0.2057, -0.1614] | not_matched |
| VAL | Random control | +0.0079 | -0.0009 | +0.0713 | Conditional bias | B_cond | -0.0177 [-0.0364, +0.0016] | not_matched |
| VAL | Stratified control | +0.0360 | +0.0259 | +0.0801 | Conditional bias | B_cond | -0.1707 [-0.1922, -0.1495] | not_matched |
| VAL | Text | +0.0069 | -0.0023 | +0.0814 | Conditional bias | B_cond | +0.0409 [+0.0224, +0.0605] | not_matched |
| TEST | Soft-T1 | -0.0020 | -0.0088 | +0.0879 | One-sided coverage | B_pos | +0.0579 [+0.0455, +0.0704] | matched |
| TEST | Soft-T2 | -0.0002 | -0.0068 | +0.0863 | One-sided coverage | B_pos | +0.0588 [+0.0466, +0.0714] | matched |
| TEST | Soft-T4 | +0.0013 | -0.0054 | +0.0865 | One-sided coverage | B_pos | +0.0568 [+0.0447, +0.0691] | matched |
| TEST | SwapFilter | +0.0356 | +0.0280 | +0.1140 | One-sided coverage | B_pos | -0.1758 [-0.1906, -0.1618] | matched |
| TEST | Random control | +0.0017 | -0.0050 | +0.0867 | One-sided coverage | B_pos | +0.0086 [-0.0040, +0.0211] | matched |
| TEST | Stratified control | +0.0306 | +0.0234 | +0.0918 | One-sided coverage | B_pos | -0.1593 [-0.1733, -0.1462] | matched |
| TEST | Text | -0.0028 | -0.0094 | +0.0948 | One-sided coverage | B_pos | +0.0664 [+0.0536, +0.0791] | matched |
| TEST | Soft-T1 | -0.0335 | -0.0399 | -0.0261 | Teacher forced A/B | B_pos | +0.0280 [+0.0150, +0.0410] | not_matched |
| TEST | Soft-T2 | -0.0316 | -0.0378 | -0.0277 | Teacher forced A/B | B_pos | +0.0289 [+0.0159, +0.0422] | not_matched |
| TEST | Soft-T4 | -0.0302 | -0.0365 | -0.0275 | Teacher forced A/B | B_pos | +0.0269 [+0.0136, +0.0398] | not_matched |
| TEST | SwapFilter | +0.0042 | -0.0029 | +0.0000 | Teacher forced A/B | B_pos | -0.2058 [-0.2215, -0.1913] | matched |
| TEST | Random control | -0.0297 | -0.0361 | -0.0273 | Teacher forced A/B | B_pos | -0.0214 [-0.0343, -0.0083] | not_matched |
| TEST | Stratified control | -0.0009 | -0.0080 | -0.0222 | Teacher forced A/B | B_pos | -0.1893 [-0.2040, -0.1754] | matched |
| TEST | Text | -0.0342 | -0.0404 | -0.0192 | Teacher forced A/B | B_pos | +0.0364 [+0.0233, +0.0496] | not_matched |
| TEST | Soft-T1 | -0.0340 | -0.0408 | -0.0120 | Teacher-decisive subset | B_pos | +0.0414 [+0.0278, +0.0557] | not_matched |
| TEST | Soft-T2 | -0.0313 | -0.0381 | -0.0130 | Teacher-decisive subset | B_pos | +0.0411 [+0.0279, +0.0551] | not_matched |
| TEST | Soft-T4 | -0.0300 | -0.0369 | -0.0128 | Teacher-decisive subset | B_pos | +0.0385 [+0.0250, +0.0523] | not_matched |
| TEST | SwapFilter | -0.0042 | -0.0122 | +0.0000 | Teacher-decisive subset | B_pos | -0.1764 [-0.1921, -0.1602] | matched |
| TEST | Random control | -0.0310 | -0.0377 | -0.0139 | Teacher-decisive subset | B_pos | -0.0056 [-0.0190, +0.0088] | not_matched |
| TEST | Stratified control | -0.0050 | -0.0125 | -0.0107 | Teacher-decisive subset | B_pos | -0.1607 [-0.1756, -0.1459] | matched |
| TEST | Text | -0.0355 | -0.0423 | -0.0082 | Teacher-decisive subset | B_pos | +0.0485 [+0.0345, +0.0630] | not_matched |
| TEST | Soft-T1 | -0.0020 | -0.0088 | +0.0879 | Conditional bias | B_cond | +0.0469 [+0.0341, +0.0602] | not_matched |
| TEST | Soft-T2 | -0.0002 | -0.0068 | +0.0863 | Conditional bias | B_cond | +0.0481 [+0.0354, +0.0611] | not_matched |
| TEST | Soft-T4 | +0.0013 | -0.0054 | +0.0865 | Conditional bias | B_cond | +0.0461 [+0.0335, +0.0591] | not_matched |
| TEST | SwapFilter | +0.0356 | +0.0280 | +0.1140 | Conditional bias | B_cond | -0.1912 [-0.2063, -0.1764] | not_matched |
| TEST | Random control | +0.0017 | -0.0050 | +0.0867 | Conditional bias | B_cond | -0.0031 [-0.0161, +0.0102] | not_matched |
| TEST | Stratified control | +0.0306 | +0.0234 | +0.0918 | Conditional bias | B_cond | -0.1740 [-0.1886, -0.1601] | not_matched |
| TEST | Text | -0.0028 | -0.0094 | +0.0948 | Conditional bias | B_cond | +0.0544 [+0.0411, +0.0677] | not_matched |
| OOD | Soft-T1 | -0.0127 | -0.0369 | +0.0861 | One-sided coverage | B_pos | +0.0460 [+0.0038, +0.0874] | not_matched |
| OOD | Soft-T2 | -0.0122 | -0.0361 | +0.0806 | One-sided coverage | B_pos | +0.0430 [+0.0033, +0.0820] | not_matched |
| OOD | Soft-T4 | -0.0070 | -0.0305 | +0.0802 | One-sided coverage | B_pos | +0.0489 [+0.0084, +0.0880] | not_matched |
| OOD | SwapFilter | +0.0138 | -0.0128 | +0.1429 | One-sided coverage | B_pos | -0.0560 [-0.1101, -0.0022] | matched |
| OOD | Random control | -0.0208 | -0.0460 | +0.0810 | One-sided coverage | B_pos | +0.0011 [-0.0428, +0.0443] | not_matched |
| OOD | Stratified control | +0.0073 | -0.0188 | +0.1048 | One-sided coverage | B_pos | -0.0771 [-0.1253, -0.0280] | matched |
| OOD | Text | -0.0143 | -0.0386 | +0.0960 | One-sided coverage | B_pos | +0.0405 [-0.0032, +0.0847] | not_matched |
| OOD | Soft-T1 | -0.0452 | -0.0682 | -0.0568 | Teacher forced A/B | B_pos | -0.0112 [-0.0521, +0.0295] | not_matched |
| OOD | Soft-T2 | -0.0446 | -0.0674 | -0.0623 | Teacher forced A/B | B_pos | -0.0141 [-0.0518, +0.0238] | not_matched |
| OOD | Soft-T4 | -0.0395 | -0.0617 | -0.0626 | Teacher forced A/B | B_pos | -0.0082 [-0.0457, +0.0303] | not_matched |
| OOD | SwapFilter | -0.0187 | -0.0428 | +0.0000 | Teacher forced A/B | B_pos | -0.1132 [-0.1652, -0.0621] | not_matched |
| OOD | Random control | -0.0533 | -0.0772 | -0.0619 | Teacher forced A/B | B_pos | -0.0560 [-0.1012, -0.0131] | not_matched |
| OOD | Stratified control | -0.0252 | -0.0503 | -0.0381 | Teacher forced A/B | B_pos | -0.1342 [-0.1819, -0.0861] | not_matched |
| OOD | Text | -0.0468 | -0.0708 | -0.0469 | Teacher forced A/B | B_pos | -0.0167 [-0.0600, +0.0272] | not_matched |
| OOD | Soft-T1 | -0.0357 | -0.0563 | -0.0218 | Teacher-decisive subset | B_pos | +0.0248 [-0.0154, +0.0669] | not_matched |
| OOD | Soft-T2 | -0.0372 | -0.0575 | -0.0286 | Teacher-decisive subset | B_pos | +0.0197 [-0.0183, +0.0582] | not_matched |
| OOD | Soft-T4 | -0.0303 | -0.0500 | -0.0299 | Teacher-decisive subset | B_pos | +0.0229 [-0.0148, +0.0620] | not_matched |
| OOD | SwapFilter | -0.0186 | -0.0415 | +0.0000 | Teacher-decisive subset | B_pos | -0.0808 [-0.1324, -0.0307] | not_matched |
| OOD | Random control | -0.0438 | -0.0673 | -0.0338 | Teacher-decisive subset | B_pos | -0.0209 [-0.0666, +0.0239] | not_matched |
| OOD | Stratified control | -0.0201 | -0.0437 | -0.0145 | Teacher-decisive subset | B_pos | -0.0827 [-0.1296, -0.0343] | not_matched |
| OOD | Text | -0.0387 | -0.0594 | -0.0188 | Teacher-decisive subset | B_pos | +0.0130 [-0.0299, +0.0573] | not_matched |
| OOD | Soft-T1 | -0.0127 | -0.0369 | +0.0861 | Conditional bias | B_cond | +0.0397 [-0.0046, +0.0852] | not_matched |
| OOD | Soft-T2 | -0.0122 | -0.0361 | +0.0806 | Conditional bias | B_cond | +0.0371 [-0.0051, +0.0802] | not_matched |
| OOD | Soft-T4 | -0.0070 | -0.0305 | +0.0802 | Conditional bias | B_cond | +0.0432 [+0.0010, +0.0863] | not_matched |
| OOD | SwapFilter | +0.0138 | -0.0128 | +0.1429 | Conditional bias | B_cond | -0.0704 [-0.1270, -0.0140] | not_matched |
| OOD | Random control | -0.0208 | -0.0460 | +0.0810 | Conditional bias | B_cond | -0.0068 [-0.0536, +0.0401] | not_matched |
| OOD | Stratified control | +0.0073 | -0.0188 | +0.1048 | Conditional bias | B_cond | -0.0898 [-0.1411, -0.0372] | not_matched |
| OOD | Text | -0.0143 | -0.0386 | +0.0960 | Conditional bias | B_cond | +0.0326 [-0.0132, +0.0801] | not_matched |
