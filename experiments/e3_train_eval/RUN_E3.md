# E3 training, adapter evaluation, and smoke checks

> **Historical run log.** Written while the E3 table builders and the trainer lived on separate
> team branches (`kc/…`, `kw/…`), which is why some sections switch branches and hand off files.
> On `main` all code is together: build tables with `experiments/e3_training_tables/`, then train
> and evaluate with `experiments/e3_train_eval/run_formal.py`. Commit hashes below are provenance
> records (preserved as `archive/*` tags).

## Supplementary within-order confidence control

Results: [three-seed report](../../reports/e3_within_confidence_three_seed.md)
(val/test/OOD, paired intervals and verification manifest) and
[selection diagnostics](../../reports/e3_within_confidence_seed2.md).

`strat-within-swapsize` is a supplementary control next to `strat-swapsize`. It does
not alter the H2 confidence bins. Only the confidence used for subset stratification changes:

```
p_order = softmax([lp_a, lp_b, lp_c])  # restricted slots, T=1
confidence = (max(p_XY) + max(p_YX)) / 2
```

The maximum is taken BEFORE combining orders; no content averaging is performed.
This measures per-presentation certainty, not calibrated difficulty or correctness.
Both consistent and inconsistent decisive judgments can have high confidence.
TIE remains one of the three slots in the maximum.

Reuse the same full 8,000-pair E1 Text pool, including teacher ties, the same
5 confidence quintiles x 3 character-length-gap terciles (fit on that train pool),
and the existing selection RNG. In each stratum, uniformly sample without replacement
the number of pairs retained there by SwapFilter. Overlap with SwapFilter is allowed.
Both orders and the original hard teacher targets are copied unchanged. This condition
does NOT additionally restrict the candidate pool to decisive teacher pairs.
Duplicate quantile boundaries fail explicitly, as in the original control; no silent
bin-count or candidate-pool changes are made.

On a checkout with the `e3_training_tables` builders available, run from repository root using the
updated entry bundle (the original remote bundle does not include this condition):

```bash
PYTHONPATH="$PWD/src:$PWD/experiments/e3_training_tables" uv run --no-sync python \
  /absolute/path/to/updated-entry/train_e3.py \
  --condition strat-within-swapsize --seed 0 --prepare-only
```

Repeat with seeds 1 and 2 when ready to inspect all three selections. This only
exports data; it loads no model. Outputs are separately named
`data/e3_tables/strat-within-swapsize__s<seed>.parquet` and `.json`, and existing
exports are not overwritten. The JSON records the formula, cut points, per-stratum
pool/SwapFilter/selected counts, overlap/Jaccard, label metrics, and confidence/length
summaries for the pool, SwapFilter and selection. Compare these diagnostics with
the original control before deciding whether to train. Strong residual overlap is
a possible finding, not a reason to force inconsistent samples into the control.

The new condition is also accepted by `run_formal.py` and `eval_e3.py` through their
shared condition list. Training requires the corrected kw trainer and the exported
table, just like the existing conditions. No new GPU validation is implied.

## Formal runs: teammate handoff

Code branch: **`xf/e3-training-pipeline`**, directory
`experiments/e3_train_eval/`. This branch adds only Xichun's entry scripts,
tests and instructions; it does not modify or merge kc/kw. Real smoke runs
already completed on the user's L4 with vLLM 0.34.0 for Soft-T2 and SwapFilter:
20 training steps, saved adapters and 16 pairs on each of val/test/ood. Those
are pipeline checks, not formal results or evidence for H2/H3.

### 1. Install scripts outside the checkout

On a configured GPU VM, from repository root:

```bash
git fetch origin
mkdir -p "$HOME/e3-formal-entry"
git archive origin/xf/e3-training-pipeline experiments/e3_train_eval \
  | tar -x --strip-components=2 -C "$HOME/e3-formal-entry"
bash "$HOME/e3-formal-entry/check_offline.sh"
```

Use a new directory so the earlier smoke-entry bundle is preserved. No Git
checkout or merge is performed by this installation. Dependencies are the
team's existing GPU `uv` environment and the five inputs listed below.

### 2. Prepare only your assigned conditions and seeds on kc

Example: one formal `soft-t2` seed 0 run. Do not assign the same condition/seed
to more than one teammate. All commands run from repository root.

```bash
git switch kc/e3-distillation-recipes
uv run --no-sync python "$HOME/e3-formal-entry/run_formal.py" prepare \
  --conditions soft-t2 --seeds 0
```

Existing smoke-export tables may be reused after rebuilding and checking their
targets, source hashes, condition and seed. The smoke adapter is NOT reused.

### 3. Train and evaluate on corrected kw

```bash
git switch kw/e1-gold-rerun
tmux new -s e3-formal
```

Inside tmux, first inspect the plan (no model/GPU work):

```bash
export PATH="$HOME/.local/bin:$PATH"
uv run --no-sync python "$HOME/e3-formal-entry/run_formal.py" run \
  --conditions soft-t2 --seeds 0 --plan-only
```

Then explicitly start the assigned job:

```bash
uv run --no-sync python -u "$HOME/e3-formal-entry/run_formal.py" run \
  --conditions soft-t2 --seeds 0
```

Formal training always starts from the fixed original student, 500 optimizer
steps, effective batch 32, micro-batch 2, LR 1e-4, true batch-mean gradients.
The final adapter is evaluated on the FULL val/test/ood splits using vLLM in
a separate process. There is no pair limit and no evaluation-temperature change.
Output: `runs/e3/soft-t2__s0/`, separate from `runs/e3_smoke/`.

Use the same `--conditions` and `--seeds` in prepare and run. Each accepts
multiple space-separated values. Conditions: `soft-t1 soft-t2 soft-t4 swapfilter
rand-swapsize strat-swapsize`; seeds: `0 1 2`. Their Cartesian product is the
assignment; there is no implicit all-runs default. To train all six for one seed,
list all six conditions with that seed. E1 Text is referenced, not retrained.

The runner checks the validated dependency commits recorded in VALIDATION.json:
kc `5f1267735631a9b53901231edd7545fd1ea06d23`, kw
`9521c6976f7cddb7a4cb0627f87f56382baeb3d0`. If a teammate's branch has advanced,
it stops rather than changing that branch or silently using untested code. A
read-only detached checkout of the recorded commit can be used after verifying
the local worktree is clean. Do not change commits while a job is running.

Any failed command stops the assigned sweep immediately. Re-running the same
assignment verifies and skips completed training/evaluation, then resumes an
interrupted training from the last checkpoint (saved by the shared trainer
about every 30 minutes). If there is no checkpoint yet, inspect/archive the
partial run before retrying; the entry deliberately refuses to overwrite it.
Do not change inputs, code, settings or package environment mid-run.

Matched agreement follows writeup/METRICS.md §8. `--splits val` can defer test/OOD; rerun
with the full split list later and verified training/val outputs will be skipped.
Temperature selection uses three-seed validation A only, never test or OOD.

### 4. Share each assigned result

After checking the output, upload ONLY the run directory you own:

```bash
gcloud storage rsync --recursive runs/e3/soft-t2__s0 \
  gs://fme-team-bucket/runs/e3/soft-t2__s0
```

Alternatively add `--upload` to the formal runner: it uploads each assigned
run only after its requested evaluations succeed. Confirm assignment ownership
first; bucket sync does not coordinate across teammates' independent VMs.
Never sync the whole runs tree from a teammate's VM. Smoke runs, raw inputs,
weights and adapters do not belong in Git. The later E3 collector and H2/H3
analysis are not included here. Track Flex VM duration and sync completed runs
before its stop deadline; tmux does not survive a VM stop as a running job.

### Persistent logs and optional automatic stop

Every non-plan invocation writes a combined, flushed stdout/stderr log to
`runs/e3_pipeline_logs/<UTC timestamp>-<phase>-<pid>.log`, plus a corresponding
`.status.json` recording the assigned matrix, last command, completion or error.
Training/evaluation child tracebacks are captured too. Each restart uses a new
log; existing logs are preserved. `--log-file PATH` overrides the default and
appends to that file. Logs/status files remain on the VM persistent disk across
SSH disconnections and VM stops. They are not automatically uploaded by the
per-run `--upload` option.

For all nine filter/control runs, uploading each completed run and stopping the
VM only after the whole assignment succeeds:

```bash
uv run --no-sync python -u "$HOME/e3-formal-entry/run_formal.py" run \
  --conditions swapfilter rand-swapsize strat-swapsize --seeds 0 1 2 \
  --upload --stop-vm-on-success
```

Automatic stop is OFF unless requested. Before starting expensive work the
runner verifies it is in a GCE Linux guest and checks passwordless permission
for `/sbin/shutdown`. After all training/evaluation/upload commands succeed,
it schedules `sudo -n /sbin/shutdown -h +1` (one minute later), saves status and
closes the log. Google documents guest-OS shutdown as a supported way to stop
a Compute Engine instance:
<https://docs.cloud.google.com/compute/docs/instances/stop-start-instance>.
Cancel a scheduled shutdown during that minute with `sudo shutdown -c`.
Any task/upload failure or Ctrl+C stops the pipeline without scheduling this
shutdown; the normal Flex deadline and team idle-shutdown remain independent.
Do not use this option if other jobs on the same VM must keep running. Stopping
the VM does not delete its persistent disk or the separately configured NAT.

Detach tmux with Ctrl+B then D; detach is not Ctrl+C. Reconnect later:

```bash
tmux attach -t e3-formal
ls -lt runs/e3_pipeline_logs/
tail -n 80 runs/e3_pipeline_logs/ACTUAL_LOG_FILENAME.log
cat runs/e3_pipeline_logs/ACTUAL_LOG_FILENAME.status.json
```

Use the actual filename shown by `ls`. Even while training runs in another
tmux window, these files show its output and last active command. A VM stop
during work can leave status at `running`; it records the last observed state,
not a live external monitor. Per-run `train_log.jsonl` also records each optimizer
step. Reconnect/restart the VM before reading files from a stopped guest.

---

These entry files reuse the existing `e3_training_tables` builders and corrected `posbias.train`.
They do not copy the training loop. Gradient settings follow `docs/decisions.md`:
`GRAD_SCALING="mean"`, micro-batch 2.

## Inputs and environment

Run on the team's Linux L4 VM after `vm_bootstrap.sh`, `make demo`, `make test`.
From the repository root, check `nvidia-smi` and CUDA. Keep long jobs in tmux.

Required files (not included in Git or this entry bundle):

- `data/pairs_v1.parquet` (frozen train/val/test/ood pairs)
- `data/teacher_v1/train.parquet` (Soft and stratified subset)
- `runs/e1/text__s{0,1,2}/train_table.parquet` (all three exact Text pools)

H2's `conf_bins.json` is needed for later analysis, not training. Inspect bucket
object sizes before downloading; copy only the required inputs. No entry
downloads datasets automatically. The first real training run loads the
1.5B student from Hugging Face if it is not cached; evaluation reuses that base.

## Separate kc and kw branches, using files as the handoff

Keep the delivered entry files outside the checkout, for example
`$HOME/e3-entry/`: the delivered Python/shell files and this README.
This prevents branch switches from removing the new scripts. It also records
their SHA256 hashes separately from each branch's Git SHA. No branch merge is
needed. Commit/review the scripts with the team before formal experiments.

On **kc**, from repo root:

```bash
git fetch origin
git switch kc/e3-distillation-recipes
bash "$HOME/e3-entry/smoke_e3.sh" prepare
```

This exports full tables (including response text), manifests, input hashes,
label metrics and subset diagnostics to ignored `data/e3_tables/`. It does
not load a model. Existing exports are not overwritten.

On **corrected kw**, from the same repo root:

```bash
git switch kw/e1-gold-rerun
tmux new -s e3-smoke
export PATH="$HOME/.local/bin:$PATH"
bash "$HOME/e3-entry/smoke_e3.sh" run
```

This trains Soft-T2 and SwapFilter seed 0 for 20 optimizer steps each, then
evaluates 16 pairs **in both orders** from each of val/test/ood with vLLM in
a separate process. Output is `runs/e3_smoke/`, not the formal run tree.
These are pipeline checks, not H2/H3 results. The recipe's loss need not fall
monotonically across different batches; it must remain finite.

If a smoke train is interrupted after a checkpoint, rerun the same command.
The entry checks table/budget/code identity, restores via the shared trainer,
and discards log rows beyond the restored checkpoint. If it dies before its
first checkpoint, inspect/archive that partial run and use a fresh run root.
Do not reuse an old checkpoint with changed table, steps, seed, or code.

## Individual commands

Export any of the six conditions on kc (substitute condition and seed):

```bash
PYTHONPATH="$PWD/src:$PWD/experiments/e3_training_tables" uv run python "$HOME/e3-entry/train_e3.py" \
  --condition soft-t2 --seed 0 --prepare-only
```

Train that exported table on kw with the default formal budget:

```bash
uv run python -u "$HOME/e3-entry/train_e3.py" \
  --condition soft-t2 --seed 0 \
  --train-table data/e3_tables/soft-t2__s0.parquet
```

Formal default: 8,000-pair source pool, 500 steps, effective batch 32,
micro-batch 2, LR 1e-4. Smaller subsets cycle with the same update budget.
Nonstandard settings must use a different `--runs-root`. A dirty checkout is
rejected for formal training; external entry hashes are recorded. Text remains
the existing E1 reference, not a seventh new condition. No temperature is
selected by these scripts.

Evaluate a saved adapter independently, or rerun only a missing split:

```bash
uv run python -u "$HOME/e3-entry/eval_e3.py" \
  --condition soft-t2 --seed 0 --split val test ood --skip-existing
```

Evaluation writes `config.json`, `presentations.parquet`, `metrics.json` and a
hashed completion marker into each source run's `eval/<split>/`. Greedy is
primary; constrained is sensitivity. Evaluation never rescales logits by the
training temperature. Human ties in OOD use `posbias.metrics` unchanged;
decisive-human counts and prompt-cluster counts are recorded. Existing completed
outputs are skipped only after validating their identity and hashes. If an
output is incomplete, inspect it before retrying. Final H2/H3 paired contrasts
and the 2,000-replicate analysis belong to the later collector, not this CLI.

The `--backend hf` option is for local development only and is prohibited for
formal `runs/e3` output. It is not evidence of vLLM parity or L4 correctness.

## Offline integration tests

From repo root, after fetching the two remote refs, run:

```bash
bash "$HOME/e3-entry/check_offline.sh"
```

The helper builds a disposable snapshot from the two refs and runs tests there;
it never switches or merges the working branches. Tests use synthetic data and random tiny Qwen2 models with a locally built
tokenizer. They make no model/dataset downloads. Real L4/vLLM smoke validation
is still required before the formal sweep.
