# E2 sweep: training seed 2 on a second VM

For: Kane. Written 2026-11-22 by Nanshun.

**TL;DR.**
- *What I'm asking:* train the 8 **seed-2** E2 runs on your VM with `train_seed2.sh` (~15 GPU-hours, about $8.5 at the flex rate).
- *Where they go:* the script uploads each finished run to `gs://fme-team-bucket/runs/e2/`.
- *What you skip:* no evaluation and no `run_all.sh`. My VM evaluates all 24 runs and builds the tables.
- *Payoff:* the sweep finishes in about 34 h instead of 49 h.

## 1. Where the sweep stands

- **My VM (`posbias-nw-l4`, 1× L4)** runs `run_all.sh` from `9521c69` (your `kw/e1-gold-rerun`).
  - It started 2026-11-22 16:27 (VM clock).
  - Each run takes about 1.9 h: ~1,650 tokens/s, ~13.5 s per step, 500 steps.
- **PREFLIGHT §4 (a)–(e) all passed on my VM.**
  - *Gold:* 9 metric files, all with `grad_scaling` "mean" and `micro_batch` 2.
  - *GPU tests:* 69 passed, 0 skipped.
  - *Smoke test:* label B_pos 0.25.
  - *Evaluation:* `eval_e2.py` re-scored gold s1/s2 at B_pos 0.0165/0.0984 and A 0.6816/0.6835, against the E1 values 0.016/0.097 and 0.683.

## 2. The split

| | My VM | Your VM |
|---|---|---|
| Trains | seeds 0 and 1 (16 runs) | **seed 2 (8 runs)** |
| Evaluates | all 24 runs | nothing |
| Builds `reports/e2_*.json` | yes | no |

**Why it works:**
- `run_all.sh` skips any run whose folder already has a `train_config.json`. Before my VM reaches seed 2, I copy your finished seed-2 folders into my `runs/e2/`, so it skips them and goes on to evaluation.
- All 24 runs are then scored by one vLLM engine on one VM, so the scoring is identical for every run.

## 3. Timeline and the handoff rule

- **My VM reaches seed 2** after 16 runs: roughly **2026-11-23 ~23:00 (VM clock)**.
- **Your 8 runs take about 15 h.** If you start by about 2026-11-23 08:00, all 8 are done in time.
- **Handoff:**
  - *If you finish early:* tell me, and I copy the 8 folders straight away.
  - *Otherwise:* around **2026-11-23 21:00** I copy whatever seed-2 runs you have finished and message you.
- **After my message, stop the script (Ctrl+C) and upload nothing more.** Any seed-2 run you hadn't finished by then is trained on my VM. Without this rule, both VMs would write the same bucket folder.

## 4. Steps on your VM

Run them in order. The VM needs to be a `g2-standard-4` with 1× **L4**, for the same numerics as the other 16 runs, and with ≥ 16 h of run time left. You can check that with `gcloud compute instances describe <vm> --zone=<zone> --format="value(creationTimestamp,scheduling.maxRunDuration)"`.

**(a) Check out exactly the commit my VM trains with.** The `git_sha` in every `train_config.json` will then match.

```bash
cd ~/position-bias-transfer
git fetch origin
git checkout --detach 9521c69
git status                                    # clean ("HEAD detached at 9521c69 ... nothing to commit")
uv sync --all-extras
git status --short                            # must print nothing (if uv.lock changed: git checkout uv.lock)
ls -lh data/pairs_v1.parquet                  # 49M; if missing: gcloud storage cp gs://fme-team-bucket/data/pairs_v1.parquet data/
```

**(b) Copy the script out of the repo.** Keeping it out of the checkout keeps the checkout clean; `train_e2.py` refuses to write to `runs/e2` from a dirty tree.

```bash
git show origin/nw/e2-seed2-handoff:experiments/nw-e2-corruption/train_seed2.sh > ~/train_seed2.sh
```

**(c) Make sure no other seed-2 data is lying around.** Both must print nothing or "0":

```bash
ls -d runs/e2/*__s2 2>/dev/null
gcloud storage ls gs://fme-team-bucket/runs/e2/ 2>/dev/null | grep -c '__s2/'
```

If either prints something, stop and message me before starting.

**(d) Run the trainer tests on the GPU (~1 min).** This includes the resume test.

```bash
uv run pytest tests/test_train.py tests/test_conditions.py -q   # 69 passed, nothing skipped
```

**(e) Start the seed-2 runs in tmux.**

```bash
tmux new -s e2s2
cd ~/position-bias-transfer && source $HOME/.local/bin/env
bash ~/train_seed2.sh
```

**What `train_seed2.sh` does:**
- *Before training, it refuses to start* unless:
  - HEAD is `9521c69` and the tree is clean;
  - `train.py` has `GRAD_SCALING = "mean"` and `MICRO_BATCH = 2`;
  - `data/pairs_v1.parquet` exists.
- *It trains* `dir-q25__s2`, `noise-q25__s2`, …, `noise-q100__s2`, in the same order as `run_all.sh`, with `--micro-batch 2`.
- *After each finished run,* it uploads `runs/e2/<run>__s2/` to `gs://fme-team-bucket/runs/e2/<run>__s2/`.
- *Logs* go to `~/e2_seed2_logs/<run>.log`, outside `runs/`.

The first line should read `dir-q25 s2: 2000 of 8000 pairs treated, label B_pos=+0.2500, label A=0.8750`. Detach with Ctrl+B, then D.

## 5. While it runs

- **Progress:** `wc -l ~/position-bias-transfer/runs/e2/*__s2/train_log.jsonl`. A finished run has 500 lines.
- **GPU:** `nvidia-smi` should show ~99% utilization and ~5 GB in use.
- **If the VM stops:**
  1. Start it again.
  2. Open `tmux new -s e2s2`.
  3. Run `cd ~/position-bias-transfer && source $HOME/.local/bin/env && bash ~/train_seed2.sh` again.

  Finished runs are skipped, and the interrupted run resumes from its last checkpoint (taken every 30 min).

## 6. When it's done (or at the handoff)

1. Check the uploads:

   ```bash
   gcloud storage ls gs://fme-team-bucket/runs/e2/*__s2/train_config.json | wc -l      # 8 (or how many finished)
   gcloud storage cat gs://fme-team-bucket/runs/e2/dir-q25__s2/train_config.json | grep -E '"(git_sha|grad_scaling|micro_batch|label_B_pos)"'
   ```

   Expect `git_sha` starting `9521c69`, `grad_scaling` "mean", `micro_batch` 2 and `label_B_pos` 0.25.
2. Message me the number of finished runs.
3. Stop your VM.

## 7. Please don't

- **Run `eval_e2.py`, `run_all.sh` or `make push-runs`.** Evaluation happens on my VM, and `make push-runs` would upload your whole `runs/` folder.
- **Train seeds 0 or 1, or change code on the VM.** Every run must come from a clean `9521c69`.
- **Upload anything after my handoff message** (§3).

## 8. What I do afterwards (for reference)

1. Copy your finished seed-2 runs into my `runs/e2/`, in a separate tmux window, while my sweep keeps running:

   ```bash
   for d in $(gcloud storage ls gs://fme-team-bucket/runs/e2/ | grep '__s2/$'); do
     name=$(basename "$d")
     gcloud storage ls "${d}train_config.json" >/dev/null 2>&1 && gcloud storage rsync -r "$d" "runs/e2/$name"
   done
   ```

2. My `run_all.sh` then skips those runs, trains any seed-2 runs still missing, and evaluates all 24 on test and ood.
3. Once there are 24 trained and 48 evaluated, it builds `reports/e2_test.json` and `reports/e2_ood.json`.
   - `collect_e2.py` stops if any run differs in `grad_scaling`, `micro_batch`, `lr`, `steps` or `effective_batch`.
4. I commit the reports and open the results PR.
