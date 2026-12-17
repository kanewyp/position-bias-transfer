"""E2 evaluation: score each trained E2 adapter on test and ood with VLLMJudge (BUILD_GUIDE
§8.5: reported numbers come from vLLM). Writes eval/<split>/ next to the adapter, in the same
format as experiments/e1_transmission/04_eval_trained.py (§4.3).

One vLLM engine serves every adapter, one LoRARequest per adapter (§8.3), so the base model is
loaded once instead of 24 times. Splits that already have metrics.json are skipped, so the
script can simply be re-run after a preemption.

Usage:
  uv run python experiments/e2_label_corruption/eval_e2.py                    # all finished runs
  uv run python experiments/e2_label_corruption/eval_e2.py --runs dir-q25__s0 noise-q25__s0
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
from posbias.train import run_metadata

STUDENT = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_MODEL_LEN = 2048 + 16
SPLITS = ("test", "ood")


def _pending(run_dir: Path, splits: list[str]) -> list[str]:
    return [s for s in splits if not (run_dir / "eval" / s / "metrics.json").exists()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", help="run folder names under --runs-root (default: all)")
    ap.add_argument("--runs-root", default="runs/e2")
    ap.add_argument("--splits", nargs="*", default=list(SPLITS))
    args = ap.parse_args()

    root = Path(args.runs_root)
    if args.runs:
        run_dirs = [root / name for name in args.runs]
    else:
        run_dirs = sorted(p for p in root.glob("*__s*") if (p / "train_config.json").exists())
    for run_dir in run_dirs:
        if not (run_dir / "adapter").exists():
            raise SystemExit(f"{run_dir / 'adapter'} not found; train this run first")
    todo = [(d, _pending(d, args.splits)) for d in run_dirs]
    todo = [(d, splits) for d, splits in todo if splits]
    if not todo:
        print("Nothing to evaluate: every requested split already has metrics.json.")
        return

    import torch
    from vllm.lora.request import LoRARequest

    pairs = pd.read_parquet("data/pairs_v1.parquet")
    presentations = {
        s: to_presentations(pairs.loc[pairs["split"] == s].sort_values("pair_id"))
        for s in args.splits
    }
    judge = VLLMJudge.from_pretrained(
        STUDENT, max_model_len=MAX_MODEL_LEN, enable_lora=True, max_lora_rank=16
    )
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    meta = run_metadata()

    for lora_id, (run_dir, splits) in enumerate(todo, start=1):
        train_config = json.loads((run_dir / "train_config.json").read_text())
        seed = int(train_config["seed"])
        adapter_dir = run_dir / "adapter"
        judge.lora_request = LoRARequest(
            lora_name=run_dir.name, lora_int_id=lora_id, lora_path=str(adapter_dir)
        )
        for split in splits:
            pres = presentations[split]
            eval_dir = run_dir / "eval" / split
            eval_dir.mkdir(parents=True, exist_ok=True)
            print(f"{run_dir.name}: scoring {len(pres)} {split} presentations...")
            t0 = time.time()
            scored = judge.score(pres)
            elapsed = time.time() - t0

            point = metrics.compute_metrics(scored, "greedy_slot")
            constrained = metrics.compute_metrics(scored, "constrained_slot")
            cis = metrics.bootstrap_ci(scored, "greedy_slot", n_boot=1000, seed=seed)
            config = {
                "experiment": "e2",
                "condition": train_config.get("condition"),
                "mode": train_config.get("mode"),
                "q": train_config.get("q"),
                "seed": seed,
                "model": STUDENT,
                "adapter": str(adapter_dir),
                "split": split,
                "prompt_version": core.PROMPT_VERSION,
                "n_pairs": int(pres["pair_id"].nunique()),
                "seconds": round(elapsed, 1),
                "gpu": gpu,
                "fallback_rate": float((scored["scoring_method"] == "exact").mean()),
                **meta,
            }
            (eval_dir / "config.json").write_text(json.dumps(config, indent=2))
            scored.to_parquet(eval_dir / "presentations.parquet", index=False)
            # metrics.json last: its presence marks the split as done
            (eval_dir / "metrics.json").write_text(
                json.dumps({"greedy": point, "constrained": constrained, "greedy_ci95": cis}, indent=2)
            )
            print(f"  B_pos={point['B_pos']:+.4f}  A={point['A']:.4f}  F_flip={point['F_flip']:.4f}")

    print("E2 evaluation complete.")


if __name__ == "__main__":
    main()
