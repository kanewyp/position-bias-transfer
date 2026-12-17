# experiments/

One folder per experiment step. Each script states its usage in its header; run everything from
the repository root. Outputs go to `runs/<experiment>/<condition>__s<seed>/` (git-ignored; published
as release assets, see the top-level README), and final tables to `reports/`.

| Folder | What it does | Report | Needs | Owner |
|---|---|---|---|---|
| [`pilot/`](pilot/) | Token-length percentiles: checks every judge prompt fits the 2,048-token limit | §4 | CPU | Yipeng Wang |
| [`data_freeze/`](data_freeze/) | Builds the frozen Arena + MT-Bench pair file `data/pairs_v1.parquet` and the data funnel | §4 | CPU | Yipeng Wang |
| [`e1_transmission/`](e1_transmission/) | Teacher labelling; Base, Gold and Text students; E1 transmission analysis | §5.1, App. D | L4 GPU / CPU | Yipeng Wang |
| [`e2_label_corruption/`](e2_label_corruption/) | E2 directional vs. matched-noise label corruption: training, evaluation, read-outs | §5.2, App. E | L4 GPU / CPU | Nanshun Wang |
| [`e2_logit_decomposition/`](e2_logit_decomposition/) | Log-odds decomposition into position and content components | §5.2, App. E | CPU | Yipeng Wang |
| [`e3_training_tables/`](e3_training_tables/) | E3 training tables: SwapFilter, soft targets, size- and difficulty-matched controls, confidence bins | §3, App. B | CPU | Kristen Jady Chan |
| [`e3_train_eval/`](e3_train_eval/) | E3 student training and evaluation pipeline | §5.3 | L4 GPU | Xichun Fan |
| [`e3_analysis/`](e3_analysis/) | E3 statistics: bootstrap, matched-agreement verdicts, sensitivity, figures (steps 1–5) | §5.3, App. F | CPU | Jiayao Sun |
| [`e3_within_order_control/`](e3_within_order_control/) | Within-order confidence control: verification and analysis | §5.3, App. B, F | CPU | Xichun Fan |
| [`final_runs/`](final_runs/) | SwapAvg students, added E2 doses (12.5%, 37.5%), Offset/TwoPass baselines | §5.2–5.3, App. E–F | L4 GPU / CPU | Yipeng Wang |
| [`e4_efficiency/`](e4_efficiency/) | Throughput and cost benchmark | §7, App. H | L4 GPU | Xichun Fan |

E5 (MT-Bench, out of distribution) has no folder of its own: it re-runs the E1–E3 read-outs with
`--split ood` (§5.4, App. G).

Shared code lives in `src/posbias/` and is imported, never copied; content↔slot conversion,
prompts and verdict tokens always go through `posbias.core`, metrics through `posbias.metrics`.
Self-checks that are not part of `make test`:

```bash
PYTHONPATH=src uv run python experiments/e3_training_tables/selfcheck.py
bash experiments/e3_train_eval/check_offline.sh
PYTHONPATH=src uv run python -m pytest experiments/e4_efficiency/test_benchmark.py
PYTHONPATH=src:experiments/e3_analysis uv run --with matplotlib python -m pytest experiments/e3_analysis/
```
