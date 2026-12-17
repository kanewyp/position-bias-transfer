"""E2 training (BUILD_GUIDE §9.4, §10): Gold labels with a fraction q of the decisive training
pairs corrupted, either directionally ("dir": first-shown wins in both orders) or with
disagreement-matched noise ("noise": alternating first/second wins). Everything else (pairs,
prompt, LoRA, optimizer, steps, batch) is identical to E1 Gold.

q = 0 is not trained here: it is E1 Gold (runs/e1/gold__s*), read by collect_e2.py.

Seeds 3-5 (added 2026-11-25 for q = 0.25, extended to every q on 2026-11-27; docs/decisions.md)
give six seeds for every condition, both modes; each seed draws its own treated set via
selection_seed(seed), nested across q as for s0-s2.

Usage:
  uv run python experiments/e2_label_corruption/train_e2.py --mode dir --q 0.25 --seed 0
  bash experiments/e2_label_corruption/run_extra_seeds.sh     # dir/noise q = 0.25, seeds 3-5
  QS="0.5 0.75 1.0" bash experiments/e2_label_corruption/run_extra_seeds.sh   # other doses, seeds 3-5
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import pandas as pd

from posbias import train as trainer
from posbias.conditions import (
    build_corrupted_table,
    build_gold_table,
    label_metrics,
    selection_seed,
)

Q_VALUES = (0.125, 0.25, 0.375, 0.5, 0.75, 1.0)  # 0.125/0.375: dir only (decisions 2026-12-02)
PAIRS_PATH = "data/pairs_v1.parquet"
SEEDS = (0, 1, 2, 3, 4, 5)  # s3-s5 added 2026-11-25 (docs/decisions.md)

def condition_name(mode: str, q: float) -> str:
    return f"{mode}-q{100 * q:g}"  # dir-q25, dir-q12.5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dir", "noise"], required=True)
    ap.add_argument("--q", type=float, choices=Q_VALUES, required=True)
    ap.add_argument("--seed", type=int, choices=SEEDS, required=True)
    ap.add_argument("--n-pairs", type=int, default=trainer.N_PAIRS)
    ap.add_argument("--steps", type=int, default=trainer.S_STEPS)
    ap.add_argument("--effective-batch", type=int, default=trainer.E_BATCH)
    ap.add_argument("--micro-batch", type=int, default=trainer.MICRO_BATCH)
    ap.add_argument("--lr", type=float, default=trainer.LR)
    ap.add_argument("--runs-root", default="runs/e2")
    args = ap.parse_args()

    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    if dirty and args.runs_root == "runs/e2":  # smoke tests (other --runs-root) may run dirty
        raise SystemExit(f"Uncommitted changes; commit before training:\n{dirty}")

    condition = condition_name(args.mode, args.q)
    run_dir = Path(args.runs_root) / f"{condition}__s{args.seed}"
    if (run_dir / "train_config.json").exists():
        raise SystemExit(f"{run_dir} is already finished; not overwriting it (BUILD_GUIDE pitfall 12)")

    pairs = pd.read_parquet(PAIRS_PATH)
    gold = build_gold_table(pairs.loc[pairs["split"] == "train"], args.n_pairs)
    table = build_corrupted_table(gold, args.q, args.seed, args.mode)
    n_treated = int(table.loc[table["treated"], "pair_id"].nunique())
    lbl = label_metrics(table)
    print(
        f"{condition} s{args.seed}: {n_treated} of {gold['pair_id'].nunique()} pairs treated, "
        f"label B_pos={lbl['label_B_pos']:+.4f}, label A={lbl['label_A']:.4f}"
    )

    trainer.train(
        table,
        run_dir,
        args.seed,
        steps=args.steps,
        effective_batch=args.effective_batch,
        micro_batch=args.micro_batch,
        lr=args.lr,
        extra_config={
            "experiment": "e2",
            "condition": condition,
            "mode": args.mode,
            "q": args.q,
            "n_treated_pairs": n_treated,
            "selection_seed": selection_seed(args.seed),
            "train_data": PAIRS_PATH,
        },
    )


if __name__ == "__main__":
    main()
