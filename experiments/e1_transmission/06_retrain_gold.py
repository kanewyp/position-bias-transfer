"""Retrain E1's Gold condition with the shared trainer (posbias.train).

Why: the original runs/e1/gold__s0 was corrupted by the old trainer's resume bug (it resumed at
step 266 from a micro_batch-4 checkpoint without restoring the LoRA weights). All three seeds are
retrained so Gold comes from one trainer, and s1/s2 double as a reproducibility check against the
originals, archived at runs/e1/_superseded/gold__s*. See docs/decisions.md (2026-11-21).

The original E1 runs used experiments/e1_transmission/03_train.py at d8d9050: true batch-mean gradients
((loss / accumulation_steps).backward()) with micro_batch = 2. Hence GRAD_SCALING = "mean" and
micro_batch = 2 here. Output goes to the canonical runs/e1/gold__s<seed>/ (BUILD_GUIDE §4.3), which
E2 reads as q = 0. Evaluate afterwards with 04_eval_trained.py --condition gold --seed <seed>.

Seeds 3-5 were added on 2026-11-25 (six Gold seeds in total, decided before any s3-s5 result; see
docs/decisions.md). They use exactly the same trainer and settings as s0-s2. Gold's seed SD is about
four times Text's, so the extra seeds go to Gold only; Text stays at s0-s2.

Usage (on the VM, from a clean committed checkout):
  uv run python experiments/e1_transmission/06_retrain_gold.py --seed 0
  bash experiments/e1_transmission/run_gold_seeds.sh        # trains and evaluates s3-s5
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import pandas as pd

from posbias import train as trainer
from posbias.conditions import build_gold_table

PAIRS_PATH = "data/pairs_v1.parquet"
MICRO_BATCH = 2  # the original E1 runs' value (their train_config.json)
GOLD_SEEDS = (0, 1, 2, 3, 4, 5)  # s0-s2 trained 2026-11-21; s3-s5 added 2026-11-25


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, choices=GOLD_SEEDS, required=True)
    args = ap.parse_args()

    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    if dirty:
        raise SystemExit(f"Uncommitted changes; commit before training:\n{dirty}")

    run_dir = Path(f"runs/e1/gold__s{args.seed}")
    config_path = run_dir / "train_config.json"
    if config_path.exists():
        if "grad_scaling" not in json.loads(config_path.read_text()):  # written only by posbias.train
            raise SystemExit(f"{run_dir} is an original E1 run; move it to runs/e1/_superseded/ first")
        print(f"{run_dir} already finished, skipping")
        return

    trainer.GRAD_SCALING = "mean"  # the original E1 runs used the true batch mean (d8d9050)
    pairs = pd.read_parquet(PAIRS_PATH)
    gold = build_gold_table(pairs.loc[pairs["split"] == "train"], trainer.N_PAIRS)
    print(f"gold s{args.seed}: {gold['pair_id'].nunique()} pairs, {len(gold)} rows -> {run_dir}")
    trainer.train(
        gold,
        run_dir,
        args.seed,
        micro_batch=MICRO_BATCH,
        extra_config={
            "experiment": "e1",
            "condition": "gold",
            "train_data": PAIRS_PATH,
            "note": (
                "retrain with posbias.train; originals archived at runs/e1/_superseded/"
                if args.seed <= 2
                else "additional Gold seed (six in total), added 2026-11-25; same settings as s0-s2"
            ),
        },
    )


if __name__ == "__main__":
    main()
