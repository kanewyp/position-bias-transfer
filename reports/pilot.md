# Pilot (BUILD_GUIDE.md §13.1)

## 1. Token-length percentiles

Max judge-prompt tokens across both orders, by split/source (D2 limit = 2048).

| Source | Split | N pairs | p50 | p90 | p95 | p99 | max |
|---|---|---:|---:|---:|---:|---:|---:|
| arena | test | 6781 | 665 | 1135 | 1336 | 1766 | 2031 |
| arena | train | 23724 | 662 | 1153 | 1355 | 1764 | 2047 |
| arena | val | 3251 | 642 | 1136 | 1326 | 1734 | 2020 |
| mtbench | ood | 910 | 561 | 1048 | 1269 | 1506 | 2042 |

Overall max: 2047 (D2 limit 2048; must be ≤ 2048).

