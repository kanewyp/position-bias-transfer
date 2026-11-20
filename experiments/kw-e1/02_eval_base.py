"""E1 Base condition (BUILD_GUIDE): the untrained student (no LoRA, no training) scored with
VLLMJudge on val/test/ood -> runs/e1/base__s0/eval/<split>/. A pseudo-run: no adapter/,
no train_table.parquet (BUILD_GUIDE §4.3).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from posbias import core, metrics
from posbias.data import to_presentations
from posbias.judge import VLLMJudge

STUDENT = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_MODEL_LEN = 2048 + 16
RUN_DIR = Path("runs/e1/base__s0")


def main() -> None:
    pairs = pd.read_parquet("data/pairs_v1.parquet")
    judge = VLLMJudge.from_pretrained(STUDENT, max_model_len=MAX_MODEL_LEN)

    for split in ("val", "test", "ood"):
        split_pairs = pairs.loc[pairs["split"] == split].sort_values("pair_id")
        pres = to_presentations(split_pairs)
        eval_dir = RUN_DIR / "eval" / split
        eval_dir.mkdir(parents=True, exist_ok=True)

        print(f"Scoring {len(pres)} {split} presentations ({len(split_pairs)} pairs)...")
        t0 = time.time()
        scored = judge.score(pres)
        elapsed = time.time() - t0

        point = metrics.compute_metrics(scored, "greedy_slot")
        constrained = metrics.compute_metrics(scored, "constrained_slot")
        cis = metrics.bootstrap_ci(scored, "greedy_slot", n_boot=1000, seed=0)
        config = {
            "condition": "base",
            "model": STUDENT,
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

    print("Base evaluation complete.")


if __name__ == "__main__":
    main()