# Final runs: SwapAvg (E3) and two low E2 doses

**Status: done (2026-12-03).** All 18 runs finished at commit b9ac4bf. Results: `reports/final_runs.md`;
interpretation: `writeup/E2.md` and `writeup/E3.md`. Raw runs (no adapters needed): the rsync below.

18 training runs over five VMs. What and why, and the decision rules fixed in advance:
`docs/decisions.md`, 2026-12-02.

| Group | Runs, in order | GPU time (estimate) |
|---|---|---:|
| 1 | swapavg-soft s0, swapavg-hard s2, dir-q12.5 s0, dir-q37.5 s0 | 8.3 h |
| 2 | swapavg-hard s0, dir-q12.5 s3, dir-q37.5 s3, dir-q12.5 s5 | 8.2 h |
| 3 | swapavg-soft s1, dir-q12.5 s4, dir-q37.5 s4, dir-q37.5 s5 | 8.2 h |
| 4 | swapavg-hard s1, dir-q12.5 s1, dir-q37.5 s1 | 6.2 h |
| 5 | swapavg-soft s2, dir-q12.5 s2, dir-q37.5 s2 | 6.2 h |

## Run (on your VM, from a clean checkout of the agreed commit)

```bash
tmux new -s final
bash experiments/final_runs/run_group.sh --group N --plan-only   # list my runs
bash experiments/final_runs/run_group.sh --smoke                 # once on every VM, before the real run
bash experiments/final_runs/run_group.sh --group N               # train, evaluate, upload
```

- The script installs the locked environment (`uv.lock`), downloads the inputs and checks their SHA256
  against the files E1-E3 used.
- Re-run the same command after any interruption. It skips finished work, resumes from the last
  30-minute checkpoint and retries failed runs. It uploads only this group's run folders and log.
- Progress: `cat runs/_final_logs/group-N/status.txt`. Finished when it says `ALL DONE`.
- Without access to the team bucket (reproducing from the release), first run
  `bash scripts/download_artifacts.sh`, then prefix the commands with `NO_UPLOAD=1`.
- Same commit and environment for everyone: do not `git pull` while a group is running.

## Analyse (laptop, no GPU)

```bash
bash scripts/download_artifacts.sh runs           # saved runs from the GitHub release
uv run python experiments/final_runs/analyze.py    # writes reports/final_runs.{json,md} and _per_run.csv
```

It also works before the new runs exist (missing conditions are listed at the top).

## Where the code is

- SwapAvg labels: `build_swapavg_table` in `experiments/e3_training_tables/training_table.py`, used by
  `experiments/e3_train_eval/train_e3.py` (conditions `swapavg-soft`, `swapavg-hard`).
- New doses: `experiments/e2_label_corruption/train_e2.py --q 0.125 | 0.375`.
- Offline tests: `PYTHONPATH=src:experiments/e3_training_tables:experiments/e3_train_eval uv run pytest experiments/e3_train_eval/test_entry.py`
