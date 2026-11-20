"""E1 full-scale teacher labeling (BUILD_GUIDE §8.4): score the teacher (frozen, no training) on
the first 12,000 train pairs (-> data/teacher_v1/train.parquet, used later as Text's training
targets) and on all of val/test/ood (-> runs/e1/teacher__s0/eval/<split>/, one of E1's four
conditions). Shards every 2,000 presentations and skips finished keys on restart (BUILD_GUIDE §8.4).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from posbias import core, metrics
from posbias.data import to_presentations
from posbias.judge import VLLMJudge

TEACHER = "Qwen/Qwen2.5-7B-Instruct"
MAX_MODEL_LEN = 2048 + 16
N_TRAIN_PAIRS = 12_000
SHARD_SIZE = 2_000
TEACHER_LABELS_DIR = Path("data/teacher_v1")
RUN_DIR = Path("runs/e1/teacher__s0")


def _score_split(judge: VLLMJudge, pres: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    """Score `pres` in shards of SHARD_SIZE, skipping presentations already saved in out_path."""
    done = pd.read_parquet(out_path) if out_path.exists() else None
    done_keys = set(zip(done["pair_id"], done["order"], strict=True)) if done is not None else set()
    todo = pres[~pres.apply(lambda r: (r["pair_id"], r["order"]) in done_keys, axis=1)]
    results = [done] if done is not None else []
    for start in range(0, len(todo), SHARD_SIZE):
        shard = todo.iloc[start : start + SHARD_SIZE]
        if shard.empty:
            continue
        scored = judge.score(shard)
        results.append(scored)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(results, ignore_index=True).to_parquet(out_path, index=False)
        print(f"  shard {start}-{start + len(shard)} / {len(todo)} done, saved to {out_path}")
    return pd.read_parquet(out_path)


def main() -> None:
    pairs = pd.read_parquet("data/pairs_v1.parquet")
    judge = VLLMJudge.from_pretrained(TEACHER, max_model_len=MAX_MODEL_LEN)

    # 1) Train labels (first 12,000 train pairs, both orders) -> data/teacher_v1/train.parquet
    train_pairs = pairs.loc[pairs["split"] == "train"].sort_values("pair_id").head(N_TRAIN_PAIRS)
    train_pres = to_presentations(train_pairs)
    TEACHER_LABELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Scoring {len(train_pres)} train presentations ({len(train_pairs)} pairs)...")
    _score_split(judge, train_pres, TEACHER_LABELS_DIR / "train.parquet")

    # 2) val/test/ood (E1 "teacher" condition) -> runs/e1/teacher__s0/eval/<split>/
    for split in ("val", "test", "ood"):
        split_pairs = pairs.loc[pairs["split"] == split].sort_values("pair_id")
        split_pres = to_presentations(split_pairs)
        eval_dir = RUN_DIR / "eval" / split
        print(f"Scoring {len(split_pres)} {split} presentations ({len(split_pairs)} pairs)...")
        t0 = time.time()
        scored = _score_split(judge, split_pres, eval_dir / "presentations.parquet")
        elapsed = time.time() - t0

        point = metrics.compute_metrics(scored, "greedy_slot")
        constrained = metrics.compute_metrics(scored, "constrained_slot")
        cis = metrics.bootstrap_ci(scored, "greedy_slot", n_boot=1000, seed=0)
        config = {
            "condition": "teacher",
            "model": TEACHER,
            "split": split,
            "prompt_version": core.PROMPT_VERSION,
            "n_pairs": len(split_pairs),
            "seconds": round(elapsed, 1),
            "fallback_rate": float((scored["scoring_method"] == "exact").mean()),
        }
        (eval_dir / "config.json").write_text(json.dumps(config, indent=2))
        (eval_dir / "metrics.json").write_text(
            json.dumps({"greedy": point, "constrained": constrained, "greedy_ci95": cis}, indent=2)
        )
        print(f"  B_pos={point['B_pos']:+.4f}  A={point['A']:.4f}  F_flip={point['F_flip']:.4f}")

    print("Teacher labeling complete.")


if __name__ == "__main__":
    main()