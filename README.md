# Bias In, Bias Out? Auditing Position-Bias Transfer When LLM Judges Are Distilled

COMS 4995 Foundation Model Engineering — final project, Team 3:
Jiayao Sun, Kristen Jady Chan, Nanshun Wang, Xichun Fan, Yipeng Wang (Columbia University).

We distill a frozen **Qwen2.5-7B-Instruct** judge into a **Qwen2.5-1.5B-Instruct LoRA** student on
Chatbot Arena pairs and audit what happens to **position bias** (preferring whichever response is
shown first). Every pair is judged and trained in both orders, which separates slot preference from
content preference exactly. The final report is submitted separately; this repository contains all
code, the result files behind every number in it, and the commands to reproduce them.

## Main results

| Question | Answer | Key numbers (Arena test) |
|---|---|---|
| **E1** Does distillation pass the teacher's bias on? | Yes, in full | Teacher labels add B_pos **+0.295** to the student, 133% of the teacher's own +0.221; the same student on human labels is unbiased (−0.007) |
| **E2 / H1** Does label bias *cause* student bias? | Yes | Directional label bias drives student bias at every dose (slope +1.086); equally many random label errors do not |
| **E3 / H2** Do soft (logit) targets help? | No difference detected | Soft-4 − Text: ΔB_pos −0.010 |
| **E3 / H3–H4** Does removing the position signal help? | Yes | SwapFilter / SwapAvg cut B_pos 0.29 → 0.04 and F_flip 0.40 → 0.14, at agreement matched to the single-pass 7B teacher |
| **E4** Is the debiased student practical? | Yes | 3.5× teacher throughput, 71% lower cost per judgment |
| **E5** Does it hold out of distribution (MT-Bench)? | Mostly | Transmission, dose–response and recipe effects replicate; the agreement comparison with the teacher is inconclusive |

Per-experiment write-ups with decision rules, robustness checks and limitations:
[`writeup/`](writeup/README.md). Metric definitions: [`writeup/METRICS.md`](writeup/METRICS.md).

## Repository layout

```
src/posbias/             shared, unit-tested library
  core.py                orders, slots, content<->slot mapping, judge prompt, verdict tokens
  data.py                Arena/MT-Bench loading, prompt-grouped split, both-order expansion
  judge.py               HF and vLLM judges (verdict log-probs after the "[[" prefix)
  conditions.py          training-label conditions (Gold, Text, E2 corruption, ...)
  train.py               LoRA verdict distillation (shared trainer)
  metrics.py             B_pos, F_flip, A, A½, coverage, bootstrap, matched-agreement rule
tests/                   unit tests for src/ (make test, < 1 min, CPU)
experiments/             one folder per experiment step (index: experiments/README.md)
reports/                 committed result tables/JSON behind the report (index: reports/README.md)
writeup/                 checked conclusions per experiment (E1–E5) and metric reference
docs/                    design spec, plan, dated decision log, GPU VM runbook
scripts/
  reference_e2e.py       minimal end-to-end template: data -> judge -> metrics -> run folder
  download_artifacts.sh  fetch frozen data and saved runs from the GitHub release
  reproduce_cpu.sh       recompute every reported number from the saved runs (CPU)
  gcp/                   GPU VM creation and bootstrap helpers
```

## Reproducing the results

Setup (Python 3.11, [uv](https://docs.astral.sh/uv/); all versions pinned in `uv.lock`). The reported GPU runs used
CUDA 13.0, PyTorch 2.14, vLLM 0.34.0 and Transformers 5.20 on GCP image `common-cu129-ubuntu-2204-nvidia-580`
(NVIDIA driver 580). Models download from Hugging Face on first use; no token is needed.

```bash
uv sync --extra dev --extra ml   # laptop / CPU
make test                        # unit tests, < 1 min (the vLLM test is skipped without the GPU extra)
make demo                        # offline end-to-end run on toy data with a fake judge (seconds)
```

### 1. Recompute every number from the saved runs (CPU, ~15 min)

Model outputs are not committed (1.6 GB). The frozen data and every evaluation's per-presentation
verdicts and log-probabilities are attached to the
[`v1.0-submission` release](https://github.com/kanewyp/position-bias-transfer/releases/tag/v1.0-submission):

```bash
make download     # bash scripts/download_artifacts.sh  -> data/ and runs/ (SHA-256 checked)
make reproduce    # bash scripts/reproduce_cpu.sh       -> regenerates reports/ and E3 outputs
```

The script ends with a diff against the committed results. Expected: no numeric change; only three
E3 inventory files differ, because they record the local copy instead of the team bucket as data
source. The E3 figures are kept unless `experiments/e3_analysis/step5_outputs/` is deleted first.

| Report item | Produced by | Output |
|---|---|---|
| Table 1, Tables 7–8, App. D (E1) | `experiments/e1_transmission/05_collect_e1.py --split {test,val,ood}`, `reports/e1.py` | `reports/e1*.json`, `reports/e1.md` |
| Figure 2, Tables 9–10, App. E (E2) | `experiments/e2_label_corruption/collect_e2.py`, `experiments/e2_logit_decomposition/decompose.py`, `reports/e2.py` | `reports/e2_*.json`, `reports/logit_decomposition_*.json`, `reports/e2.md` |
| SwapAvg, added E2 doses, Offset/TwoPass (Tables 2, 13, 14) | `experiments/final_runs/analyze.py` | `reports/final_runs.{md,json}` |
| Table 2, Figure 3, Tables 11–13, App. F (E3) | `experiments/e3_analysis/` steps 1–5, `experiments/e3_within_order_control/analyze.py` | `experiments/e3_analysis/{outputs,step5_outputs}/`, `reports/e3_within_*` |
| Table 3, App. G (E5, MT-Bench) | the same scripts with `--split ood` | `*_ood.json`, `ood` rows |
| Table 4, App. H (E4) | `experiments/e4_efficiency/benchmark.py summarize` (GPU timing run; the release has its per-model `metrics.json`, not the per-presentation files `summarize` checks, so this step is skipped) | `reports/e4_summary.{csv,json}` |
| Section 7 GPU-hours, peak memory, deployment cost (Table 4 cost column) | `experiments/e4_efficiency/compute_accounting.py`, `experiments/e4_efficiency/deployment_cost.py` | `results/submission_extras/` |
| Section 6 human voters' first-slot rate, App. J | `experiments/data_freeze/human_vote_slot_rate.py` | `results/submission_extras/human_vote_slot_rate.csv` |
| Figure 1 (pipeline diagram) | none: a schematic drawn in LaTeX, no data | — |

### 2. Retrain and re-evaluate (GPU)

Every student was trained on one 24 GB NVIDIA L4 (GCP `g2-standard-4`, ~2 GPU-hours per student;
96 students, ~200 GPU-hours in total). On a fresh Linux GPU machine:

```bash
uv sync --all-extras                 # adds vLLM
bash scripts/download_artifacts.sh   # or rebuild data/: experiments/data_freeze/freeze_pairs.py
```

| Step | Command | Details |
|---|---|---|
| Teacher labels, E1 (Base, Gold, Text, Teacher) | `bash experiments/e1_transmission/run_all.sh`, then `run_gold_seeds.sh` | scripts `01`–`06` in the folder |
| E2 dose–response (dir / noise) | `bash experiments/e2_label_corruption/run_all.sh`, then `run_extra_seeds.sh` | [`PREFLIGHT.md`](experiments/e2_label_corruption/PREFLIGHT.md) |
| E3 training tables | `uv run python experiments/e3_training_tables/0{1,2,3,4}_*.py` | builders + `selfcheck.py` |
| E3 students | `uv run python experiments/e3_train_eval/run_formal.py {prepare,run} --conditions ... --seeds 0 1 2 --any-commit` | [`RUN_E3.md`](experiments/e3_train_eval/RUN_E3.md) |
| SwapAvg + added E2 doses | `NO_UPLOAD=1 bash experiments/final_runs/run_group.sh --group N` | [`final_runs/README.md`](experiments/final_runs/README.md) |
| E4 throughput / cost | `experiments/e4_efficiency/benchmark.py {check,prepare,run-ready,summarize}` | [`RUN_E4.md`](experiments/e4_efficiency/RUN_E4.md) |
| E4 single-request latency and GPU memory | `uv run python experiments/e4_efficiency/latency.py --model {teacher,swapfilter,...}`, then `latency.py summarize` (~15 min per model) | writes `results/submission_extras/latency/` |

To create a GCP L4 VM: `bash scripts/gcp/create_vm.sh <name>` then, on the VM,
`bash scripts/gcp/vm_bootstrap.sh`. Common problems and fixes: [`docs/VM_RUNBOOK.md`](docs/VM_RUNBOOK.md).

## Conventions

- **Both orders, always.** Every pair is judged and trained as XY and YX; content↔slot conversion,
  the prompt and verdict tokens live only in `posbias.core`, every metric in `posbias.metrics`.
- **One run = one folder:** `runs/<experiment>/<condition>__s<seed>/eval/<split>/` with
  `config.json`, `presentations.parquet`, `metrics.json` (and `complete.json` checksums).
- **Numbers come from saved runs,** recomputed with `posbias.metrics`.
- Conditions: `base`, `teacher`, `gold`, `text`, `soft-t1|t2|t4`, `dir-q12.5 … q100`,
  `noise-q25 … q100`, `swapfilter`, `rand-swapsize`, `strat-swapsize`, `strat-within-swapsize`,
  `swapavg-soft`, `swapavg-hard`. Splits: `train`, `val`, `test`, `ood` (MT-Bench).
- Design decisions are logged with dates in [`docs/decisions.md`](docs/decisions.md); the original
  plan and spec are [`docs/PROJECT_GUIDE.md`](docs/PROJECT_GUIDE.md) and
  [`docs/BUILD_GUIDE.md`](docs/BUILD_GUIDE.md).

## Data, models and licences

| Asset | Link | Licence |
|---|---|---|
| Qwen2.5-7B-Instruct (teacher) | https://huggingface.co/Qwen/Qwen2.5-7B-Instruct | Apache-2.0 |
| Qwen2.5-1.5B-Instruct (student) | https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct | Apache-2.0 |
| Qwen2.5-0.5B-Instruct (demos/tests only) | https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct | Apache-2.0 |
| Chatbot Arena Human Preference 55k | https://huggingface.co/datasets/lmsys/lmsys-arena-human-preference-55k | Apache-2.0 |
| MT-Bench Human Judgments | https://huggingface.co/datasets/lmsys/mt_bench_human_judgments | CC BY 4.0 |
| vLLM / PEFT / Transformers | github.com/vllm-project/vllm, github.com/huggingface/peft, github.com/huggingface/transformers | Apache-2.0 |

The release assets redistribute derived pairs and model verdicts from these datasets under the same
licences.
