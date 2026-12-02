# E3 Step 3 — H2 and H3

## H2 temperature selection

**T* = 4**, selected by mean Val agreement across three seeds. Exact ties favor the smaller temperature.

| Temperature | Val A mean | Seed SD |
| ---: | ---: | ---: |
| 1 | +0.6271 | 0.0016 |
| 2 | +0.6289 | 0.0004 |
| 4 | +0.6299 | 0.0035 |

### Temperature response

Entries are seed means ± sample SD in T=1, 2, 4 order. Test and OOD are descriptive.

| Split | Metric | T=1 | T=2 | T=4 | Trend |
| --- | --- | ---: | ---: | ---: | --- |
| val | A | +0.6271 ± 0.0016 | +0.6289 ± 0.0004 | +0.6299 ± 0.0035 | increases |
| val | B_pos | +0.2636 ± 0.0175 | +0.2630 ± 0.0258 | +0.2662 ± 0.0352 | nonmonotonic |
| val | F_flip | +0.3681 ± 0.0144 | +0.3664 ± 0.0172 | +0.3633 ± 0.0245 | decreases |
| val | decisive_pair_coverage | +0.9721 ± 0.0097 | +0.9710 ± 0.0049 | +0.9718 ± 0.0034 | nonmonotonic |
| test | A | +0.6039 ± 0.0018 | +0.6058 ± 0.0021 | +0.6072 ± 0.0034 | increases |
| test | B_pos | +0.2793 ± 0.0199 | +0.2802 ± 0.0304 | +0.2782 ± 0.0389 | nonmonotonic |
| test | F_flip | +0.3842 ± 0.0148 | +0.3832 ± 0.0208 | +0.3803 ± 0.0266 | decreases |
| test | decisive_pair_coverage | +0.9739 ± 0.0103 | +0.9723 ± 0.0054 | +0.9725 ± 0.0014 | nonmonotonic |
| ood | A | +0.7543 ± 0.0038 | +0.7549 ± 0.0078 | +0.7600 ± 0.0106 | increases |
| ood | B_pos | +0.1855 ± 0.0143 | +0.1826 ± 0.0312 | +0.1885 ± 0.0482 | nonmonotonic |
| ood | F_flip | +0.2588 ± 0.0202 | +0.2545 ± 0.0214 | +0.2636 ± 0.0338 | nonmonotonic |
| ood | decisive_pair_coverage | +0.9432 ± 0.0172 | +0.9377 ± 0.0130 | +0.9374 ± 0.0083 | decreases |

## H2 confidence interactions

BUILD_GUIDE §11.3 and PROJECT_GUIDE specify the maximum after content-space averaging. The shorter wording in decisions.md can also be read as averaging within-order maxima. The pinned builder and frozen artifact implement the former.

Saved Val cut points are 0.6227559121902615 and 0.9903994080151087, from `gs://fme-team-bucket/data/teacher_v1/conf_bins.json`.

Intervals use 2,000 paired prompt-cluster draws per split with RNG seed 0. A draw is shared across bins, seeds and both recipes. Seed SDs are descriptive. Val also served for temperature selection and threshold verification.

| Split | Metric | Low effect | High effect | Low − High [95% CI] | Seed SD | Undefined draws |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| val | B_pos | -0.0125 | +0.0129 | -0.0254 [-0.0435, -0.0092] | 0.0367 | 0 |
| val | A | -0.0023 | +0.0091 | -0.0114 [-0.0200, -0.0026] | 0.0033 | 0 |
| test | B_pos | -0.0132 | -0.0038 | -0.0094 [-0.0209, +0.0027] | 0.0395 | 0 |
| test | A | +0.0002 | +0.0071 | -0.0069 [-0.0129, -0.0005] | 0.0026 | 0 |
| ood | B_pos | +0.0031 | +0.0078 | -0.0047 [-0.0493, +0.0358] | 0.0451 | 0 |
| ood | A | +0.0112 | +0.0043 | +0.0069 [-0.0215, +0.0350] | 0.0072 | 0 |

Bin-level means and seed SDs are in h2_confidence_bins.csv.

| Split | Low pairs | Mid pairs | High pairs |
| --- | ---: | ---: | ---: |
| val | 1084 | 1083 | 1084 |
| test | 2362 | 2274 | 2145 |
| ood | 213 | 271 | 426 |

- The Test interaction interval for B_pos includes zero.
- The Test interaction for A is negative under the frozen definition, conditional on the saved training runs.

## H3 filtering and controls

All values below come from Step 2. Differences are SwapFilter minus the comparison recipe. The full Text comparison changes training-set size and composition. The Random Control comparison holds size fixed. The original Stratified Control also matches strata defined by content-aligned Teacher confidence and response-length gap.

| Split | Reference | Metric | Difference [95% CI] | Seed SD | s0 / s1 / s2 |
| --- | --- | --- | ---: | ---: | --- |
| val | text | B_pos | -0.2204 [-0.2400, -0.2004] | 0.0331 | -0.2165 / -0.1895 / -0.2553 |
| val | text | abs_B_pos | -0.2204 [-0.2400, -0.2004] | 0.0331 | -0.2165 / -0.1895 / -0.2553 |
| val | text | F_flip | -0.2464 [-0.2619, -0.2315] | 0.0130 | -0.2413 / -0.2368 / -0.2612 |
| val | text | A | +0.0368 [+0.0281, +0.0457] | 0.0073 | +0.0337 / +0.0315 / +0.0451 |
| val | text | decisive_pair_coverage | +0.0207 [+0.0159, +0.0261] | 0.0086 | +0.0141 / +0.0175 / +0.0305 |
| val | text | A_half | +0.0301 [+0.0214, +0.0388] | 0.0048 | +0.0292 / +0.0258 / +0.0354 |
| val | rand-swapsize | B_pos | -0.1616 [-0.1802, -0.1425] | 0.0523 | -0.1981 / -0.1017 / -0.1850 |
| val | rand-swapsize | abs_B_pos | -0.1616 [-0.1802, -0.1425] | 0.0523 | -0.1981 / -0.1017 / -0.1850 |
| val | rand-swapsize | F_flip | -0.2176 [-0.2326, -0.2034] | 0.0175 | -0.2328 / -0.1984 / -0.2216 |
| val | rand-swapsize | A | +0.0357 [+0.0272, +0.0443] | 0.0013 | +0.0343 / +0.0360 / +0.0368 |
| val | rand-swapsize | decisive_pair_coverage | +0.0309 [+0.0253, +0.0368] | 0.0091 | +0.0240 / +0.0412 / +0.0274 |
| val | rand-swapsize | A_half | +0.0262 [+0.0181, +0.0348] | 0.0026 | +0.0271 / +0.0233 / +0.0284 |
| val | strat-swapsize | B_pos | -0.0117 [-0.0206, -0.0030] | 0.0188 | -0.0178 / -0.0268 / +0.0094 |
| val | strat-swapsize | abs_B_pos | -0.0117 [-0.0206, -0.0030] | 0.0188 | -0.0178 / -0.0268 / +0.0094 |
| val | strat-swapsize | F_flip | -0.0164 [-0.0238, -0.0087] | 0.0089 | -0.0147 / -0.0260 / -0.0084 |
| val | strat-swapsize | A | +0.0076 [+0.0030, +0.0125] | 0.0041 | +0.0034 / +0.0080 / +0.0115 |
| val | strat-swapsize | decisive_pair_coverage | +0.0220 [+0.0174, +0.0271] | 0.0102 | +0.0138 / +0.0188 / +0.0335 |
| val | strat-swapsize | A_half | +0.0004 [-0.0038, +0.0049] | 0.0015 | -0.0012 / +0.0018 / +0.0005 |
| test | text | B_pos | -0.2422 [-0.2556, -0.2289] | 0.0281 | -0.2386 / -0.2161 / -0.2719 |
| test | text | abs_B_pos | -0.2422 [-0.2556, -0.2289] | 0.0281 | -0.2386 / -0.2161 / -0.2719 |
| test | text | F_flip | -0.2580 [-0.2686, -0.2476] | 0.0040 | -0.2557 / -0.2556 / -0.2626 |
| test | text | A | +0.0384 [+0.0323, +0.0445] | 0.0055 | +0.0325 / +0.0392 / +0.0435 |
| test | text | decisive_pair_coverage | +0.0192 [+0.0162, +0.0223] | 0.0105 | +0.0117 / +0.0147 / +0.0311 |
| test | text | A_half | +0.0326 [+0.0264, +0.0387] | 0.0031 | +0.0290 / +0.0347 / +0.0340 |
| test | rand-swapsize | B_pos | -0.1844 [-0.1975, -0.1715] | 0.0461 | -0.2147 / -0.1314 / -0.2072 |
| test | rand-swapsize | abs_B_pos | -0.1844 [-0.1975, -0.1715] | 0.0461 | -0.2147 / -0.1314 / -0.2072 |
| test | rand-swapsize | F_flip | -0.2256 [-0.2359, -0.2159] | 0.0197 | -0.2481 / -0.2116 / -0.2170 |
| test | rand-swapsize | A | +0.0339 [+0.0281, +0.0396] | 0.0036 | +0.0313 / +0.0380 / +0.0323 |
| test | rand-swapsize | decisive_pair_coverage | +0.0273 [+0.0234, +0.0313] | 0.0107 | +0.0199 / +0.0395 / +0.0224 |
| test | rand-swapsize | A_half | +0.0257 [+0.0199, +0.0314] | 0.0004 | +0.0255 / +0.0261 / +0.0255 |
| test | strat-swapsize | B_pos | -0.0165 [-0.0228, -0.0099] | 0.0146 | -0.0198 / -0.0292 / -0.0006 |
| test | strat-swapsize | abs_B_pos | -0.0165 [-0.0228, -0.0099] | 0.0146 | -0.0198 / -0.0292 / -0.0006 |
| test | strat-swapsize | F_flip | -0.0236 [-0.0293, -0.0178] | 0.0114 | -0.0205 / -0.0363 / -0.0140 |
| test | strat-swapsize | A | +0.0051 [+0.0016, +0.0085] | 0.0067 | -0.0026 / +0.0086 / +0.0093 |
| test | strat-swapsize | decisive_pair_coverage | +0.0222 [+0.0190, +0.0251] | 0.0131 | +0.0133 / +0.0161 / +0.0372 |
| test | strat-swapsize | A_half | -0.0020 [-0.0053, +0.0012] | 0.0053 | -0.0069 / +0.0035 / -0.0026 |
| ood | text | B_pos | -0.0965 [-0.1513, -0.0426] | 0.0056 | -0.1027 / -0.0951 / -0.0918 |
| ood | text | abs_B_pos | -0.0965 [-0.1513, -0.0426] | 0.0056 | -0.1027 / -0.0951 / -0.0918 |
| ood | text | F_flip | -0.1159 [-0.1557, -0.0793] | 0.0025 | -0.1183 / -0.1161 / -0.1133 |
| ood | text | A | +0.0281 [+0.0108, +0.0464] | 0.0047 | +0.0308 / +0.0227 / +0.0308 |
| ood | text | decisive_pair_coverage | +0.0469 [+0.0268, +0.0704] | 0.0185 | +0.0308 / +0.0429 / +0.0670 |
| ood | text | A_half | +0.0226 [+0.0056, +0.0408] | 0.0056 | +0.0288 / +0.0179 / +0.0211 |
| ood | rand-swapsize | B_pos | -0.0571 [-0.1080, -0.0062] | 0.0353 | -0.0665 / -0.0181 / -0.0868 |
| ood | rand-swapsize | abs_B_pos | -0.0571 [-0.1080, -0.0062] | 0.0353 | -0.0665 / -0.0181 / -0.0868 |
| ood | rand-swapsize | F_flip | -0.0940 [-0.1301, -0.0584] | 0.0156 | -0.1116 / -0.0817 / -0.0888 |
| ood | rand-swapsize | A | +0.0346 [+0.0196, +0.0515] | 0.0082 | +0.0422 / +0.0357 / +0.0260 |
| ood | rand-swapsize | decisive_pair_coverage | +0.0619 [+0.0356, +0.0928] | 0.0237 | +0.0516 / +0.0890 / +0.0451 |
| ood | rand-swapsize | A_half | +0.0238 [+0.0098, +0.0381] | 0.0094 | +0.0345 / +0.0170 / +0.0199 |
| ood | strat-swapsize | B_pos | +0.0211 [-0.0038, +0.0453] | 0.0237 | +0.0236 / -0.0038 / +0.0434 |
| ood | strat-swapsize | abs_B_pos | +0.0211 [-0.0038, +0.0441] | 0.0237 | +0.0236 / -0.0038 / +0.0434 |
| ood | strat-swapsize | F_flip | -0.0045 [-0.0219, +0.0128] | 0.0091 | +0.0007 / -0.0150 / +0.0007 |
| ood | strat-swapsize | A | +0.0065 [-0.0047, +0.0176] | 0.0053 | +0.0073 / +0.0008 / +0.0114 |
| ood | strat-swapsize | decisive_pair_coverage | +0.0381 [+0.0209, +0.0610] | 0.0137 | +0.0308 / +0.0297 / +0.0538 |
| ood | strat-swapsize | A_half | +0.0014 [-0.0089, +0.0114] | 0.0036 | +0.0032 / -0.0028 / +0.0037 |

On Test versus text, SwapFilter has Δ|B_pos| -0.2422 [-0.2556, -0.2289], ΔF_flip -0.2580 [-0.2686, -0.2476], and ΔA +0.0384 [+0.0323, +0.0445]. Absolute bias fell in 3/3 seeds, flips fell in 3/3, and agreement rose in 3/3.

On Test versus rand-swapsize, SwapFilter has Δ|B_pos| -0.1844 [-0.1975, -0.1715], ΔF_flip -0.2256 [-0.2359, -0.2159], and ΔA +0.0339 [+0.0281, +0.0396]. Absolute bias fell in 3/3 seeds, flips fell in 3/3, and agreement rose in 3/3.

On Test versus strat-swapsize, SwapFilter has Δ|B_pos| -0.0165 [-0.0228, -0.0099], ΔF_flip -0.0236 [-0.0293, -0.0178], and ΔA +0.0051 [+0.0016, +0.0085]. Absolute bias fell in 3/3 seeds, flips fell in 3/3, and agreement rose in 2/3.

**Original control limitation.** Content-aligned confidence can fall when two individually confident orders favor different responses. Matching on this measure partly matches on order consistency itself. The original strata can therefore favor overlap with SwapFilter. The pinned E3 build plan reports Jaccard overlap of about 0.88 across the three constructed controls. The contrasts do not establish that swap consistency alone caused the differences.

**Within-order control.** Averaging the two per-order maximum verdict probabilities would avoid directly penalizing disagreement between orders. The inspected local Git refs and shared GCS run/data listings contained no separate identified implementation, constructed table, or evaluated run for that proposal. Construction and training status remain unverified. The H3 table uses the original strat-swapsize runs.

Intervals quantify prompt-sampling uncertainty conditional on the trained runs. Seed SDs describe the three observed seed differences. Step 3 does not apply a matched-agreement verdict or a multiplicity adjustment.
