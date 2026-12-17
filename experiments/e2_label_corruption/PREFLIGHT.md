# E2 preflight: what to fix and check before the 24-run sweep

For: whoever runs E2. Written 2026-11-22.

**Run E2 from branch `kw/e1-gold-rerun`.** It contains PR #7's E2 code (`56f0e57`), the retrained
E1 Gold setup, and the fixes in §3, which are already applied. Section §3 documents them; line
numbers there refer to `56f0e57`.

**Summary.**
- *The 6 old-trainer bugs:* all of them live in the old `experiments/e1_transmission/03_train.py`. None of
  them can occur in E2 as long as E2 trains with `posbias.train`, with `GRAD_SCALING = "mean"` and
  `MICRO_BATCH = 2`.
- *Settings:* on this branch, both are already the defaults.
- *What else is needed:* §2 lists the remaining risks of a ~49-hour sweep, §3 the code changes
  (done), and §4 the checks to run on the VM before starting. §4 is still required.

## 0. Answer: which gradient scaling did E1 use?

- **The original E1 runs used `"mean"`, micro_batch 2.** All six were trained with
  `experiments/e1_transmission/03_train.py` at `d8d9050`, which uses true batch-mean gradients
  (`(loss / accumulation_steps).backward()`).
  - The "len/accumulation_steps" weighting you saw is in `59135da`.
  - That file does not compile, so it never ran.
- **E1 Gold was retrained and already matches.**
  - *Why:* the original `gold__s0` was corrupted by the old resume bug.
  - *How:* all three Gold seeds were retrained with `posbias.train`, using `"mean"` and
    micro_batch 2. The runs are in the bucket at `runs/e1/gold__s{0,1,2}` and their
    `train_config.json` records `"grad_scaling": "mean"` and `"micro_batch": 2`.
  - *Reproducibility:* new vs original s1/s2 agree within 0.007 B_pos and 0.001 A, with 98%
    identical verdicts.
  - See `docs/decisions.md` (2026-11-21, 2026-11-22) and `reports/e1.md` §4.
- **So E2 does not need to retrain Gold.** It must match Gold's settings.

## 1. The six old-trainer bugs: status in E2

| # | Bug (in `03_train.py`) | Status in E2 | Condition |
|---|---|---|---|
| 1 | File does not compile | Cannot happen | E2 never calls `03_train.py` |
| 2 | Gradient scaled by micro_batch | Fixed on this branch (PR #7 alone still defaults to `"e1"` with `MICRO_BATCH = 4`) | `"mean"` and 2 (§3.1) |
| 3 | Resume does not restore LoRA weights | Fixed in `posbias.train` | Run the torch tests on the VM (§4 b) |
| 4 | Checkpoint saved mid-accumulation | Fixed | Same |
| 5 | GPU RNG state not saved | Fixed | Same |
| 6 | Logged loss is the last micro-batch's | Fixed | — |

Bugs 3 and 4 matter most, because the sweep **will** be interrupted (§2, first row).

## 2. Other risks in the sweep, and the guard for each

| Risk | What goes wrong | Guard |
|---|---|---|
| FLEX_START VM stops after 24 h of running (`maxRunDuration` 86400 s) | The sweep is ~49 h: 24 trainings × ~1.9 h ≈ 45 h, plus ~4 h eval; ~$28 at $0.56/h. It will be stopped at least twice | Start the VM again and re-run `run_all.sh`. Finished runs are skipped and an interrupted run resumes from its checkpoint, so the resume test must pass first (§4 b) |
| `run_all.sh` continues past failures; `collect_e2.py:92-95` only warns on missing runs | A table built from fewer runs, unnoticed | Count 24 trained / 48 evaluated before collecting (§3.2), and fail on missing runs (§3.4) |
| `collect_e2.py:96-102` only warns on a micro_batch mismatch and ignores `grad_scaling` | Bug 2 comes back silently | Fail on any mismatch in `grad_scaling`, `micro_batch`, `lr`, `steps`, `effective_batch` (§3.4) |
| `train_e2.py` does not check for uncommitted changes | An edit made on the VM is not in the recorded git SHA. This is exactly how E1's trainer version became unclear | Refuse to train on a dirty tree (§3.3) |
| `eval_e2.py` swaps 24 adapters in one vLLM engine, while q = 0 was scored by E1's `04_eval_trained.py` | A broken adapter swap would silently give identical results for every run; any difference between the two scripts makes q = 0 incomparable with the other doses | Re-score E1 gold s1/s2 with `eval_e2.py` and compare (§4 d) |
| Smoke-test folders under `runs/` | `make push-runs` uploads them to the team bucket | Delete `runs/e2_smoke` and `runs/e2_check` before the sweep (§4 e) |
| Stale Gold on the VM | `make pull-runs` never deletes old files, so `collect_e2.py` could read a mix of old and new Gold | Delete the local `runs/e1/gold__s*` and sync only Gold (§4 a) |

## 3. Code changes (already applied on `kw/e1-gold-rerun`)

On top of PR #7. If E2 is run from `nw/e2-corruption` instead, these must be made there first.

### 3.1 `src/posbias/train.py:39-46`

```python
MICRO_BATCH = 2  # E1 Gold's value (runs/e1/gold__s*/train_config.json)
# How micro-batch gradients are weighted within an optimizer step:
#   "mean" - len(mb) / examples in the step: the true batch mean. Used by the original E1 runs
#            (03_train.py at d8d9050) and the retrained E1 Gold (docs/decisions.md, 2026-11-21).
#   "e1"   - len(mb) / accumulation_steps (03_train.py at 59135da, which never ran). Do not use.
GRAD_SCALING = "mean"
```

### 3.2 `experiments/e2_label_corruption/run_all.sh`

Change the default micro_batch, and refuse to start on a dirty tree:

```bash
MICRO_BATCH="${MICRO_BATCH:-2}"   # must equal E1 Gold's micro_batch (2)

if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "Uncommitted changes: commit and pull before the sweep"; exit 1
fi
```

Insert this before the two `collect` steps:

```bash
n_train=$(ls runs/e2/*__s*/train_config.json 2>/dev/null | wc -l)
n_eval=$(ls runs/e2/*__s*/eval/test/metrics.json runs/e2/*__s*/eval/ood/metrics.json 2>/dev/null | wc -l)
if [ "$n_train" -ne 24 ] || [ "$n_eval" -ne 48 ]; then
  echo "INCOMPLETE: $n_train/24 trained, $n_eval/48 evaluated; re-run this script"; exit 1
fi
```

Update the comment at lines 11-12 to: "MICRO_BATCH and GRAD_SCALING must match E1 Gold (2, "mean")."

### 3.3 `experiments/e2_label_corruption/train_e2.py`, after `args = ap.parse_args()`

```python
dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                       capture_output=True, text=True, check=True).stdout.strip()
if dirty and args.runs_root == "runs/e2":
    raise SystemExit(f"Uncommitted changes; commit before training:\n{dirty}")
```

This applies only to the real `runs/e2` folder, so smoke tests can still run.

### 3.4 `experiments/e2_label_corruption/collect_e2.py:92-102`

Replace the two warnings with:

```python
    if missing and not allow_missing:
        raise SystemExit(f"{len(missing)} runs missing: {missing} (pass --allow-missing for a partial table)")
    for key in ("grad_scaling", "micro_batch", "lr", "steps", "effective_batch"):
        values = {cfg.get(key) for cfg in configs.values()}
        if len(values) > 1:
            raise SystemExit(f"runs differ in {key}: {sorted(values, key=str)}; E2 must match E1 Gold")
```

Also add an `allow_missing` parameter to `load()` and an `--allow-missing` flag (off by default).

### 3.5 `docs/decisions.md`

Nothing to add about gradient scaling: it is logged on `kw/e1-gold-rerun` (2026-11-21, 2026-11-22).

## 4. Checks on the VM before starting (in this order)

```bash
cd ~/position-bias-transfer
git fetch origin && git checkout kw/e1-gold-rerun && git pull
git status                                               # must be clean
grep -n -E '^(GRAD_SCALING|MICRO_BATCH) =' src/posbias/train.py   # "mean" and 2
```

**(a) Sync only the new Gold, after deleting any old copy.**

```bash
rm -rf runs/e1/gold__s0 runs/e1/gold__s1 runs/e1/gold__s2
for s in 0 1 2; do gcloud storage rsync -r gs://fme-team-bucket/runs/e1/gold__s$s runs/e1/gold__s$s; done
ls runs/e1/gold__s*/eval/*/metrics.json | wc -l          # 9 (3 seeds x val/test/ood)
grep -h -o -E '"(grad_scaling|micro_batch)": *"?[a-z0-9]*' runs/e1/gold__s*/train_config.json   # mean, 2
```

Never read anything under `runs/e1/_superseded/`.

**(b) Run the trainer tests on the GPU.** This includes "resumed run = uninterrupted run"; the
laptop skips these tests.

```bash
uv run pytest tests/test_train.py tests/test_conditions.py -q    # no skipped, no failed
```

**(c) Training smoke test.** The printed label B_pos should be about +0.25, and the config should
show `mean` and `2`.

```bash
uv run python experiments/e2_label_corruption/train_e2.py --mode dir --q 0.25 --seed 0 --steps 5 --runs-root runs/e2_smoke
grep -o -E '"(grad_scaling|micro_batch)": *"?[a-z0-9]*' runs/e2_smoke/*/train_config.json
```

**(d) Evaluation equivalence and adapter-swap check (~20 min).** Re-score E1 gold s1/s2 with
`eval_e2.py`:

```bash
for s in 1 2; do mkdir -p runs/e2_check/gold__s$s; cp -r runs/e1/gold__s$s/adapter runs/e1/gold__s$s/train_config.json runs/e2_check/gold__s$s/; done
uv run python experiments/e2_label_corruption/eval_e2.py --runs-root runs/e2_check --splits test
for s in 1 2; do for d in runs/e1 runs/e2_check; do python3 -c "import json;m=json.load(open('$d/gold__s$s/eval/test/metrics.json'));m=m.get('greedy',m);print('$d s$s',round(m['B_pos'],4),round(m['A'],4))"; done; done
```

Pass criteria:
- each `e2_check` value is within 0.01 of the `e1` value (s1 B_pos ≈ 0.016, s2 ≈ 0.097; A ≈ 0.683);
- s1 and s2 clearly differ from each other.

If both seeds give the same numbers, the adapter swap is broken. Stop and fix it before the sweep.

**(e) Clean up, so nothing is pushed to the bucket.**

```bash
rm -rf runs/e2_smoke runs/e2_check
```

**(f) Start the sweep inside tmux.**

```bash
tmux new -s e2
bash experiments/e2_label_corruption/run_all.sh
```

Detach with `Ctrl+B` then `D`, and re-attach with `tmux attach -t e2`.

## 5. During the sweep

- **Check the VM at least once a day.** From a laptop:

  ```bash
  gcloud compute instances describe <vm> --zone=<zone> --format='value(status)'
  ```

  If it shows `TERMINATED`:
  1. Start the VM again: `gcloud compute instances start ...`.
  2. Inside tmux, run `bash experiments/e2_label_corruption/run_all.sh` again.
- **Check progress:**

  ```bash
  wc -l runs/e2/*__s*/train_log.jsonl
  ```

  - A finished run has exactly 500 lines.
  - `Resumed from step ...` in a log is expected after a stop.
- **Do not edit code on the VM mid-sweep.** If a fix is needed, commit it, pull, and only then
  re-run.

## 6. After the sweep

1. Confirm the run counts. The §3.2 check runs automatically; to check by hand:

   ```bash
   ls runs/e2/*__s*/train_config.json | wc -l    # 24
   ls runs/e2/*__s*/eval/{test,ood}/metrics.json | wc -l   # 48
   ```

2. Run `make push-runs`, then stop the VM.
3. `make push-runs` syncs only `runs/`. Commit `reports/e2_test.json` and `reports/e2_ood.json` by hand.

## 7. Reporting notes

- **q = 0 (E1 Gold, test).**

  | | value |
  |---|---|
  | B_pos | −0.003 / +0.016 / +0.097 (mean +0.037, seed SD 0.053) |
  | A | 0.684 |
  | F_flip | 0.149 |

  - *Seed variance:* the spread is a real seed effect. s2 is the highest on val, test and OOD,
    under both the old and the new trainer.
  - *Consequence:* a single low dose (q = 25%) may not separate from q = 0. Report the seed SD,
    and fit the slope over all seeds rather than relying on bootstrap CIs alone.
- **Fit the slope on the directional points only** (q = 0, 25, 50, 75, 100). Report noise as the
  control, not in the same fit.
- **Link to E1.** The E1 Text student was trained on labels with B_pos ≈ 0.22 (the teacher's
  bias) and reached B_pos 0.288. Check whether that point falls on the E2 directional line. If it
  does, E2 explains E1's ~100% transmission quantitatively.
