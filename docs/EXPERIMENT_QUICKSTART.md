# Starting experiments with the shared code

Use this guide after completing [TEAM_SETUP.md](TEAM_SETUP.md). Run commands from the
repository root in Bash (Windows: WSL). No GPU is needed until you choose a real model.

**Goal:** complete one small condition and save its outputs before building a sweep.
Reuse the shared definitions and evaluation machinery instead of creating independent pipelines.

## 1. Understand what already works

| Component | Use it for |
|---|---|
| [core.py](../src/posbias/core.py) | The judge prompt, verdict tokens, and content/slot conversions (`build_messages`, `to_slot`, `to_content`) |
| [data.py](../src/posbias/data.py) | Data preparation and `to_presentations`, which expands each pair into XY and YX |
| [judge.py](../src/posbias/judge.py) | `FakeJudge` for offline checks and `HFJudge` for real-model scoring |
| [metrics.py](../src/posbias/metrics.py) | `compute_metrics` and the existing single-run, prompt-clustered `bootstrap_ci` |
| [reference_e2e.py](../scripts/reference_e2e.py) | A working template: pairs → both orders → judge → metrics → saved files |

The frozen artifact is `gs://fme-team-bucket/data/pairs_v1.parquet`. It already contains
the agreed filtering and the `train`, `val`, `test`, and `ood` assignments. Do not
re-download and independently re-split the original datasets for each experiment.

**Not implemented by the reference script:** training, vLLM scoring, E2 corruption,
E3 soft-label/filter conditions, paired comparisons, or automatic frozen-data loading.
The edits below add frozen-data loading to your sandbox copy, not to the shared template.
The existing bootstrap is not a paired comparison between runs.

For research rationale read [PROJECT_GUIDE.md](PROJECT_GUIDE.md); for exact rules use
[BUILD_GUIDE.md](BUILD_GUIDE.md), especially §8–§15. Frozen choices are in
[decisions.md](decisions.md).

## 2. Start a branch and verify your environment

First check for uncommitted changes:

```bash
git status --short
```

If anything is listed, finish or safely save your work before switching branches.
Do not discard another person's changes.

```bash
git switch main
git pull --ff-only

# Change these two values for your task. Reuse them in this terminal.
INITIALS=yw
TOPIC=e2-corruption
git switch -c "$INITIALS/$TOPIC"

uv sync --extra dev --extra ml
make test
make lint
```

On an already configured GPU VM, use `uv sync --all-extras` instead of the laptop
sync command. Do not start a GPU job merely to check that the skeleton works.

Branch convention: `<initials>/<topic>`, for example `yw/e2-corruption`.
Use an existing branch with `git switch` if you are resuming work.

## 3. Run the existing offline example

```bash
make demo
```

This uses six toy pairs and a fake judge that always chooses the first answer.
It writes the following under `runs/demo/fake-first__s0/eval/toy/`:

- `config.json`: arguments and run metadata.
- `presentations.parquet`: one scored row per pair/order.
- `metrics.json`: greedy and constrained metrics, plus greedy confidence intervals.

Expected sanity check: `B_pos = 1`, `F_flip = 1`, and human agreement `A = 0.5`.
These are plumbing checks, not research results.

**Caution:** `make demo` rewrites that fixed demo location. The reference script does
not prevent overwrites; use a new output directory for your own work.

## 4. Copy the template into your own sandbox

```bash
EXPERIMENT_DIR="experiments/$INITIALS-$TOPIC"
mkdir -p "$EXPERIMENT_DIR"

# Stop rather than overwrite if you already have a run.py here.
if [ -e "$EXPERIMENT_DIR/run.py" ]; then
  echo "run.py already exists; keep it and resume your work."
else
  cp scripts/reference_e2e.py "$EXPERIMENT_DIR/run.py"
fi

uv run python "$EXPERIMENT_DIR/run.py" --help
```

Work in this folder first. Do not import code from somebody else's experiment
folder. See [experiments/README.md](../experiments/README.md).

## 5. Download the frozen data once

Your user or VM service account needs bucket access; follow [TEAM_SETUP.md](TEAM_SETUP.md)
if permission is denied.

```bash
mkdir -p data
gcloud storage cp --no-clobber \
  gs://fme-team-bucket/data/pairs_v1.parquet \
  data/pairs_v1.parquet
```

Inspect the saved split sizes:

```bash
uv run python - <<'PY'
import pandas as pd

pairs = pd.read_parquet("data/pairs_v1.parquet")
print(pairs.groupby(["source", "split"]).size())
assert pairs["pair_id"].is_unique
assert pairs.groupby("prompt_id")["split"].nunique().max() == 1
PY
```

Filtering counts are documented in [data_funnel.md](../reports/data_funnel.md).
The local data directory is ignored by Git.

## 6. Adapt your sandbox copy to load frozen data

Make these edits to **your copied `run.py`**, not to the shared modules.

### A. Add this import

```python
import pandas as pd
```

### B. Replace the `--data` and `--split` argument definitions

Leave the other existing arguments in place:

```python
ap.add_argument("--data", choices=["toy", "arena", "frozen"], default="toy")
ap.add_argument(
    "--split", choices=["all", "train", "val", "test", "ood"], default="all"
)
```

### C. Replace the entire `# 1) pairs` block

Replace everything between `# 1) pairs` and `# 2) judge` with:

```python
# 1) pairs
if args.data == "frozen":
    if args.split == "all":
        ap.error("frozen data requires an explicit --split")
    pairs = pd.read_parquet("data/pairs_v1.parquet")
    pairs = pairs.loc[pairs["split"] == args.split].copy()
else:
    if args.split == "ood":
        ap.error("--split ood requires --data frozen")
    pairs = data.toy_pairs() if args.data == "toy" else data.load_arena()
    if args.split != "all":
        pairs = pairs.loc[data.split_by_prompt(pairs) == args.split].copy()

if args.n_pairs is not None:
    if args.n_pairs < 1:
        ap.error("--n-pairs must be positive")
    pairs = pairs.sort_values("pair_id").head(args.n_pairs)
```

Keep the remaining judging, both-order expansion, metrics, and output-writing code.
Always use the artifact's saved split column for frozen data: do not call
`split_by_prompt` on it. Use `val` while developing and selecting settings; reserve
`test` and `ood` for the agreed evaluations.

For a real model, the inherited code also checks prompt length using that model's
tokenizer. With the agreed Qwen tokenizers and unchanged prompt/token limit, this
should not remove additional frozen pairs. Investigate any unexpected drops rather
than silently evaluating different pair sets.

## 7. Smoke-test your copy without a GPU

Use a unique development run. The guard prevents accidental reuse of its folder:

```bash
SMOKE_RUN="runs/demo/$INITIALS-$TOPIC-smoke__s0"
if [ -e "$SMOKE_RUN" ]; then
  echo "Choose a new SMOKE_RUN path before continuing."
else
  uv run python "$EXPERIMENT_DIR/run.py" \
    --data frozen --split val --n-pairs 20 \
    --judge fake-first --seed 0 --n-boot 100 \
    --out "$SMOKE_RUN/eval/val"
fi
```

These are development outputs, not E1–E5 results. A small subset and 100 bootstrap
replicates are for speed only; final reporting follows [BUILD_GUIDE.md](BUILD_GUIDE.md) §12.

To recompute the saved metrics (after a successful run):

```bash
uv run python - "$SMOKE_RUN/eval/val/presentations.parquet" <<'PY'
import sys
import pandas as pd
from posbias import metrics

presentations = pd.read_parquet(sys.argv[1])
print(metrics.compute_metrics(presentations, "greedy_slot"))
PY
```

Optional: on a machine where model downloads and inference are appropriate, repeat
this small check with `--judge Qwen/Qwen2.5-0.5B-Instruct`, a new output directory,
and `--batch-size 1` if needed. That model is for demos only, not project results.

## 8. Build the experiment-specific part

Keep the common flow; change only the part your experiment needs:

| Experiment | Work to add | Exact rules |
|---|---|---|
| E1: bias transmission | Teacher labels and a shared LoRA training path for Gold and Text; evaluate Base/Gold/Text/Teacher on identical pairs | BUILD_GUIDE §8–§10, §12.4 |
| E2: bias dose-response | Directional and disagreement-matched noise training targets; reuse E1 Gold at q=0 | BUILD_GUIDE §9.4 |
| E3: recipes | Soft targets at T=1/2/4, swap filtering, size-matched and difficulty-matched controls; reuse E1 Text | BUILD_GUIDE §9.3, §9.5–§9.7 |
| E4: efficiency | Comparable throughput and cost measurements | BUILD_GUIDE §14 |
| E5: generalization | Evaluate existing checkpoints on `ood`; no OOD training or tuning | BUILD_GUIDE §14 |

For example, the E2 builder starts with frozen **train pairs**, assigns each pair's
two targets using `core.to_slot`, then changes targets only on treated pairs.
It must use the same treated pairs for directional/noise, nested treated sets across q,
and exactly one changed presentation per treated decisive pair in either condition.
Test those invariants before training.

All training conditions start from the same student checkpoint with matched optimizer
steps and effective batch size. Soft labels use per-order teacher probabilities and
verdict-position KL scaled by T². Do not create a separate trainer for every condition.

Build one condition/seed end to end before looping over conditions and seeds. Share
teacher labels and reusable training code instead of having each person repeat them.
Final model scoring must use the planned vLLM path and its HF cross-check, not the fake
judge or the demo model.

## 9. Save results using the shared contract

Example layout (names inside this tree are output filenames, not commands):

```text
runs/e2/dir-q25__s0/
  adapter/
  train_table.parquet
  train_log.jsonl
  train_config.json
  eval/test/
    config.json
    presentations.parquet
    metrics.json
```

Training must write the training outputs; the reference script writes only an
evaluation folder. Add required provenance such as versions, git SHA, model/adapter
identity, pair counts, timing, and hardware as specified in BUILD_GUIDE §4.3.

- Conditions: `base`, `teacher`, `gold`, `text`, `soft-t1`, `soft-t2`, `soft-t4`,
  `dir-q25` through `dir-q100`, `noise-q25` through `noise-q100`, `swapfilter`,
  `rand-swapsize`, `strat-swapsize`.
- Seeds: `s0`, `s1`, `s2`. Splits: `train`, `val`, `test`, `ood`.
- Never overwrite another run. Agree on ownership of condition/seed folders.
- Use both orders in training and evaluation. Use `core` for mappings/prompts/tokens
  and `metrics` for all metric calculations.
- Primary: `B_pos`; secondary: `F_flip`. Always report human agreement, choice rates,
  invalid rate, and decisive-pair coverage.
- Use three seeds per key trained condition, prompt-clustered CIs, and paired
  resampling for comparisons on identical pairs. Select settings on validation only.
- Paper numbers come from saved runs, not notebook memory.

Upload only your own completed run folder. For example, after producing the E2
condition above:

```bash
gcloud storage rsync --recursive \
  runs/e2/dir-q25__s0 \
  gs://fme-team-bucket/runs/e2/dir-q25__s0
```

This sync can replace matching remote files: use it only for a folder you own.
The existing `make push-runs` and `make pull-runs` sync the entire run tree; coordinate
their use so you do not replace a teammate's artifacts with stale local copies.

## 10. Validate and open a small PR

```bash
make test
make lint
git status --short
git diff --check
git diff
```

Sandbox code is excluded from the repository lint run. Exercise your modified script
directly as above; do not assume `make lint` checked it.

Stage only the files for your task. For the sandbox-only example:

```bash
git add "$EXPERIMENT_DIR/run.py"
git diff --cached
git commit -m "Add frozen-data experiment starter"
git push -u origin "$INITIALS/$TOPIC"
```

Open a PR into `main` on GitHub (or, if GitHub CLI is installed and authenticated):

```bash
gh pr create --base main --fill
```

Keep PRs small and aim to merge the same day. Sandbox-only changes need no reviewer;
shared `src/` changes need one reviewer and tests for every new function. When code
is needed by a second person or experiment, promote it from the sandbox to the shared
package with its tests in the same PR.

Record decisions as dated entries in [decisions.md](decisions.md); changing frozen
definitions requires team agreement. Never commit `.env`, datasets, adapters, model
weights, or run outputs. Check that the ignore rules still apply:

```bash
git ls-files -- .env 'data/**' 'runs/**'
git check-ignore -v .env data/pairs_v1.parquet runs/
```

The first command should print nothing. Finish by stopping GPU resources using
[TEAM_SETUP.md](TEAM_SETUP.md) §6.
