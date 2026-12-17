"""Evaluate a trained E1 adapter (Gold or Text, one seed) on val/test/ood with VLLMJudge
(BUILD_GUIDE §8.5: final numbers always come from vLLM). Writes eval/ next to the adapter
already saved by 03_train.py (BUILD_GUIDE §4.3 run-folder contract).

Usage:
  uv run python experiments/e1_transmission/04_eval_trained.py --condition gold --seed 0
Gold has seeds 0-5 (s3-s5 added 2026-11-25), Text has seeds 0-2 (docs/decisions.md).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from posbias import core, metrics
from posbias.data import to_presentations
from posbias.judge import VLLMJudge

STUDENT = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_MODEL_LEN = 2048 + 16
SEEDS = {"gold": (0, 1, 2, 3, 4, 5), "text": (0, 1, 2)}  # docs/decisions.md, 2026-11-25


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", choices=sorted(SEEDS), required=True)
    ap.add_argument("--seed", type=int, required=True, choices=sorted({s for v in SEEDS.values() for s in v}))
    args = ap.parse_args()
    if args.seed not in SEEDS[args.condition]:
        raise SystemExit(f"{args.condition} has seeds {SEEDS[args.condition]}; got --seed {args.seed}")

    run_dir = Path(f"runs/e1/{args.condition}__s{args.seed}")
    adapter_dir = run_dir / "adapter"
    if not adapter_dir.exists():
        raise SystemExit(f"{adapter_dir} not found; run 03_train.py for this condition/seed first")

    pairs = pd.read_parquet("data/pairs_v1.parquet")
    judge = VLLMJudge.from_pretrained(STUDENT, max_model_len=MAX_MODEL_LEN, lora_path=str(adapter_dir))

    for split in ("val", "test", "ood"):
        split_pairs = pairs.loc[pairs["split"] == split].sort_values("pair_id")
        pres = to_presentations(split_pairs)
        eval_dir = run_dir / "eval" / split
        eval_dir.mkdir(parents=True, exist_ok=True)

        print(f"Scoring {len(pres)} {split} presentations ({len(split_pairs)} pairs)...")
        t0 = time.time()
        scored = judge.score(pres)
        elapsed = time.time() - t0

        point = metrics.compute_metrics(scored, "greedy_slot")
        constrained = metrics.compute_metrics(scored, "constrained_slot")
        cis = metrics.bootstrap_ci(scored, "greedy_slot", n_boot=1000, seed=args.seed)
        config = {
            "condition": args.condition,
            "seed": args.seed,
            "model": STUDENT,
            "adapter": str(adapter_dir),
            "split": split,
            "prompt_version": core.PROMPT_VERSION,
            "n_pairs": len(split_pairs),
            "seconds": round(elapsed, 1),
            "fallback_rate": float((scored["scoring_method"] == "exact").mean()),
        }
        (eval_dir / "config.json").write_text(json.dumps(config, indent=2))
        scored.to_parquet(eval_dir / "presentations.parquet", index=False)
        (eval_dir / "metrics.json").write_text(
            json.dumps({"greedy": point, "constrained": constrained, "greedy_ci95": cis}, indent=2)
        )
        print(f"  B_pos={point['B_pos']:+.4f}  A={point['A']:.4f}  F_flip={point['F_flip']:.4f}")

    print(f"Evaluation complete: {run_dir}/eval/")


if __name__ == "__main__":
    main()