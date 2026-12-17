"""Evaluate one saved E3 adapter, independently of the training process.

Final results use VLLMJudge, greedy primary and constrained sensitivity. HF is
available only for development runs outside runs/e3. Training tau is never used
to rescale evaluation logits. See RUN_E3.md for the file-based branch handoff.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
from train_e3 import CONDITIONS, audit_training, provenance, sha256, write_json

from posbias import core, metrics
from posbias.data import to_presentations

STUDENT = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_MODEL_LEN = 2064


def adapter_hash(adapter: Path) -> str:
    import hashlib

    files = sorted(p for p in adapter.iterdir() if p.is_file())
    return hashlib.sha256("\n".join(f"{p.name}:{sha256(p)}" for p in files).encode()).hexdigest()


def load_judge(model_id: str, adapter: Path, backend: str):
    if backend == "vllm":
        from posbias.judge import VLLMJudge

        return VLLMJudge.from_pretrained(
            model_id, max_model_len=MAX_MODEL_LEN, lora_path=str(adapter.resolve())
        )
    from peft import PeftModel

    from posbias.judge import HFJudge

    base = HFJudge.from_pretrained(model_id, max_tokens=2048, batch_size=2)
    model = PeftModel.from_pretrained(base.model, adapter, is_trainable=False)
    return HFJudge(model, base.tok, max_tokens=2048, batch_size=2)


def evaluate(args) -> None:
    run = args.runs_root / f"{args.condition}__s{args.seed}"
    adapter = run / "adapter"
    if not adapter.is_dir():
        raise ValueError(f"adapter missing: {adapter}")
    cfg = json.loads((run / "train_config.json").read_text())
    if (cfg["condition"], cfg["seed"]) != (args.condition, args.seed):
        raise ValueError("training config condition/seed mismatch")
    if cfg["prompt_version"] != core.PROMPT_VERSION:
        raise ValueError("adapter trained with a different prompt version")
    audit_training(run, cfg["steps"])
    formal = args.runs_root.resolve() == Path("runs/e3").resolve()
    if formal and (args.backend != "vllm" or args.limit_pairs is not None):
        raise ValueError("formal E3 evaluation requires vllm and the complete frozen split")
    model_id = cfg.get("model")
    if not model_id or (formal and model_id != STUDENT):
        raise ValueError("missing or unexpected base student checkpoint")
    pairs = pd.read_parquet(args.pairs)
    if pairs["pair_id"].duplicated().any():
        raise ValueError("duplicate pair IDs in frozen data")
    frozen_hash = sha256(args.pairs)
    weights_hash = adapter_hash(adapter)
    evaluator_provenance = provenance()
    # provenance() hashes the train entry; include this entry as well.
    evaluator_provenance["eval_entry_sha256"] = sha256(Path(__file__))
    versions = {}
    for package in ("torch", "transformers", "peft", "vllm"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    judge = None
    for split in args.split:
        selected = pairs.loc[pairs["split"] == split].sort_values("pair_id")
        if args.limit_pairs is not None:
            selected = selected.head(args.limit_pairs)
        if selected.empty:
            raise ValueError(f"empty evaluation split: {split}")
        pres = to_presentations(selected)
        output = run / "eval" / split
        identity = {
            "condition": args.condition,
            "seed": args.seed,
            "model": model_id,
            "split": split,
            "backend": args.backend,
            "limit_pairs": args.limit_pairs,
            "pairs_sha256": frozen_hash,
            "adapter_sha256": weights_hash,
            "prompt_version": core.PROMPT_VERSION,
            "n_boot": args.n_boot,
            "max_model_len": MAX_MODEL_LEN,
        }
        marker = output / "complete.json"
        if marker.exists():
            saved = json.loads(marker.read_text())
            valid = saved["identity"] == identity and all(
                (output / name).is_file() and sha256(output / name) == digest
                for name, digest in saved["outputs"].items()
            )
            if args.skip_existing and valid:
                print(f"Skipping verified complete evaluation: {output}")
                continue
            raise ValueError(f"evaluation already exists or differs: {output}")
        if (output / "metrics.json").exists():
            raise ValueError(f"unverified existing metrics; inspect before retrying: {output}")
        if judge is None:
            judge = load_judge(model_id, adapter, args.backend)
        print(f"Evaluating {args.condition} s{args.seed}, {split}: {len(selected)} pairs")
        start = time.monotonic()
        scored = judge.score(pres)
        seconds = time.monotonic() - start
        keys = ["pair_id", "order"]
        if scored.duplicated(keys).any() or len(scored) != len(pres):
            raise ValueError("scorer returned duplicate or missing presentations")
        expected = pres.sort_values(keys).reset_index(drop=True)
        actual = scored.sort_values(keys).reset_index(drop=True)
        for column in ("pair_id", "order", "prompt_id", "human_label"):
            if not actual[column].equals(expected[column]):
                raise ValueError(f"scorer changed pair metadata: {column}")
        if not np.isfinite(scored[["lp_a", "lp_b", "lp_c"]].to_numpy()).all():
            raise ValueError("non-finite evaluation log-probs")
        result = {
            "greedy": metrics.compute_metrics(scored, "greedy_slot"),
            "constrained": metrics.compute_metrics(scored, "constrained_slot"),
            "greedy_ci95": metrics.bootstrap_ci(
                scored, "greedy_slot", n_boot=args.n_boot, seed=args.seed
            ),
        }
        import torch

        config = {
            **identity,
            "adapter": str(adapter.resolve()),
            "n_pairs": len(selected),
            "n_decisive_human_pairs": int(selected["human_label"].isin(["X", "Y"]).sum()),
            "n_prompt_clusters": int(selected["prompt_id"].nunique()),
            "seconds": seconds,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "versions": versions,
            "provenance": evaluator_provenance,
            "fallback_rate": float(scored["scoring_method"].eq("exact").mean())
            if "scoring_method" in scored
            else None,
            "development_only": args.backend != "vllm" or args.limit_pairs is not None,
        }
        output.mkdir(parents=True, exist_ok=True)
        tmp = output / "presentations.parquet.tmp"
        scored.to_parquet(tmp, index=False)
        os.replace(tmp, output / "presentations.parquet")
        write_json(output / "config.json", config)
        write_json(output / "metrics.json", result)
        write_json(
            marker,
            {
                "identity": identity,
                "outputs": {
                    name: sha256(output / name)
                    for name in ("config.json", "presentations.parquet", "metrics.json")
                },
            },
        )
        print(f"Saved {output}: {result['greedy']}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--condition", required=True, choices=CONDITIONS)
    ap.add_argument("--seed", type=int, choices=[0, 1, 2], required=True)
    ap.add_argument("--runs-root", type=Path, default=Path("runs/e3"))
    ap.add_argument("--pairs", type=Path, default=Path("data/pairs_v1.parquet"))
    ap.add_argument(
        "--split", nargs="+", choices=["val", "test", "ood"], default=["val", "test", "ood"]
    )
    ap.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--limit-pairs", type=int, help="development only, both orders always kept")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args(argv)
    try:
        if args.n_boot < 1 or (args.limit_pairs is not None and args.limit_pairs < 1):
            raise ValueError("bootstrap count and pair limit must be positive")
        if len(set(args.split)) != len(args.split):
            raise ValueError("duplicate split arguments")
        evaluate(args)
    except (ValueError, FileNotFoundError, KeyError) as exc:
        ap.exit(2, f"E3 evaluation: {exc}\n")


if __name__ == "__main__":
    main()
