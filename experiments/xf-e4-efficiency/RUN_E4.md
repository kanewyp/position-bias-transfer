# E4: time and cost of judging the same workload

Run commands from the repository root. This runner does not train models.
It compares the frozen teacher, base student and selected E1/E3 adapters on
1,000 held-out test pairs in both orders (2,000 presentations). Selection is
independent of test outcomes: fill in the validation-based rule and checkpoint
before timing. E3 is deliberately pending; no recipe or seed has been selected.

## Design and scope

- `prepare` samples test pairs deterministically, keeps both orders, and freezes
  the actual inputs plus hashes. Warmup uses 32 separate test pairs.
- `run` loads one model per process and warms it up. Three timed calls use the
  same input order. CUDA synchronization brackets `judge.score()`.
  vLLM workers use `spawn`, avoiding CUDA reinitialization failures from `fork`.
- The timed scope includes prompt construction/tokenization, one-token greedy
  generation, all A/B/C log-probability fallback work, and returning the scored
  frame. It excludes model loading, warmup, validation, metric computation and
  saving files. This measures the repository's complete judging path, not only
  a generation kernel and not single-request latency.
- Model loading (including any initial model download) and warmup times are
  recorded separately. Provision model weights in advance for useful startup
  measurements. The runner itself does not download datasets.
- All models share dtype, context limit, scheduler budgets, seed and one GPU.
  LoRA is enabled only where required. Prefix caching is disabled for every
  model so repetitions do not become cached-prompt benchmarks. This also makes
  fallback recomputation part of the actual measured cost; fallback rate is saved.
- Do not silently reduce batch budgets for just the teacher. If an OOM occurs,
  change the shared settings and start a NEW suite/output directory for all models.
  Keep the same GPU free of other jobs. GPU name, memory, package versions,
  code hashes and workload identity must match before summary comparison.

## Commands

On the GPU VM, use the existing environment with project dependencies and vLLM:

```bash
export PYTHONPATH=src
python experiments/xf-e4-efficiency/benchmark.py check
python experiments/xf-e4-efficiency/benchmark.py prepare
CUDA_VISIBLE_DEVICES=0 python experiments/xf-e4-efficiency/benchmark.py run-ready
python experiments/xf-e4-efficiency/benchmark.py summarize
```

Initially only Teacher and Base are enabled. `check` and `prepare` do not load
models or need CUDA. `prepare` requires the existing `data/pairs_v1.parquet`.
`run-ready` launches enabled models sequentially in independent subprocesses.
It is not a GPU job scheduler. Do not run other jobs on that GPU concurrently.

To add a selected student later, edit `models.json`:

```json
"e3_student": {
  "enabled": true,
  "model": "Qwen/Qwen2.5-1.5B-Instruct",
  "adapter": "runs/e3/CHOSEN_CONDITION__sSEED/adapter",
  "seed": 0,
  "condition": "FILL_CHOSEN_CONDITION",
  "selection": "FILL_VALIDATION_BASED_SELECTION_RULE"
}
```

Replace all placeholders and use the actual seed. Additional named model entries
can be added for e.g. Text and SwapFilter. Adapter base checkpoint and files are
validated before loading. The seed identifies training, while the shared engine
seed controls inference. Timing repetitions do not estimate training-seed variance.

If Teacher/Base are already complete, run ONLY the added model, then summarize:

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/xf-e4-efficiency/benchmark.py run --model e3_student
python experiments/xf-e4-efficiency/benchmark.py summarize
```

Keep benchmark code/settings/environment unchanged while extending the suite;
otherwise rerun every model in a new output directory. Existing runs are never
overwritten. A failed/incomplete run also requires a new output directory or
manual inspection and removal of that incomplete model folder before retrying.
Copy the config and pass `--config path/to/config.json` BEFORE the command for
a separate suite. All paths in config are relative to repository root.

## Outputs and interpretation

`runs/e4/workload/` contains frozen measured/warmup parquets and a manifest.
`runs/e4/<model>__s<seed>/eval/test/` contains:

- `config.json`: model/adapter identity, environment/settings, load/warmup times,
  input token counts, explicit timing scope and unfilled one-time GPU-hour fields.
- `presentations_r0.parquet` ... `presentations_r2.parquet`: each timed outcome.
  `presentations.parquet` is a hard link to repetition 0 for the standard contract.
- `metrics.json`: elapsed seconds, valid judgments/s, estimated USD/1k valid,
  greedy/constrained quality, fallback rate, and exact A/B top-tie count per repetition.
- `complete.json`: output checksums; incomplete or modified runs cannot be summarized.

`summary.csv` and `summary.json` report mean and sample SD over timing repetitions,
speedup vs Teacher and time reduction fraction. Valid = FIRST/SECOND/TIE, excludes
INVALID. `speedup = teacher_mean_seconds / student_mean_seconds`;
`time_reduction = 1 - student_mean_seconds / teacher_mean_seconds`.
`USD/1k valid = hourly_rate * seconds / 3600 / n_valid * 1000`.
The default $0.71/hour is the project convention, not current cloud-price verification.

Quality on 1,000 test pairs is diagnostic; use full E1/E3 evaluations for the
quality/position-bias claims. Exact equal A/B log-probabilities are counted,
but this benchmark preserves the existing greedy rule. No tie-policy change is
silently introduced. The shared `posbias.metrics` computes quality metrics.

Label-generation and training GPU-hours are separate one-time costs. Their config
fields stay null until backed by source logs; do not treat missing costs as zero.
When assembling the final E4 report, cite those source run configs/logs and state
whether labeling cost is shared across students. This benchmark does not claim
training-inclusive savings or calculate a break-even point without these inputs.

## Five-model suite selected on 2026-11-25

`models_formal_20261125.json` enables Teacher, Base, Text, SwapFilter and Soft-T4.
All timed adapters use fixed training seed 0, not the best test/validation seed.
Soft temperature is selected by the three-seed mean validation greedy A:
T1 = 0.6271403671, T2 = 0.6288834205, T4 = 0.6298574797. Thus T4 is selected;
the small descriptive difference is not a significance claim. Exact temperature
ties would select the smaller T. This suite uses the same benchmark settings
as the template and writes to `runs/e4_formal_20261125/result`.

Pass `--config experiments/xf-e4-efficiency/models_formal_20261125.json` before
each command when reproducing this suite. Prepare the corresponding three adapter
directories first. Original validation metrics, their completion markers and
500-step training configs are preserved in the run's `selection/` directory.
The default template remains unfilled for users choosing another suite.

## CPU validation

```bash
PYTHONPATH=src python -m pytest experiments/xf-e4-efficiency/test_benchmark.py -q
```

These tests validate workload pairing/disjointness, tamper rejection, timing
boundaries, cost arithmetic, pending models and the full fake-engine artifact and
summary flow. They do not measure GPU speed or establish real vLLM compatibility.
