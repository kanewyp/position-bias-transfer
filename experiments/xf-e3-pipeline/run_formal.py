"""Run an explicitly assigned E3 condition/seed matrix, without switching branches.

prepare: run on the validated kc commit; run: on the validated kw commit.
--plan-only prints commands without touching data, loading models or using a GPU.
Formal budget is fixed; smoke outputs are never used as a starting checkpoint.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from train_e3 import CONDITIONS, load_export, validate

ENTRY = Path(__file__).resolve().parent


def commands(args) -> list[list[str]]:
    result = []
    for condition in args.conditions:
        for seed in args.seeds:
            common = ["--condition", condition, "--seed", str(seed)]
            if args.phase == "prepare":
                result.append(
                    [
                        sys.executable,
                        "-u",
                        str(ENTRY / "train_e3.py"),
                        *common,
                        "--prepare-only",
                        "--skip-prepared",
                    ]
                )
            else:
                result.append(
                    [
                        sys.executable,
                        "-u",
                        str(ENTRY / "train_e3.py"),
                        *common,
                        "--train-table",
                        f"data/e3_tables/{condition}__s{seed}.parquet",
                        "--steps",
                        "500",
                        "--effective-batch",
                        "32",
                        "--micro-batch",
                        "2",
                        "--lr",
                        "0.0001",
                        "--skip-completed",
                    ]
                )
                result.append(
                    [
                        sys.executable,
                        "-u",
                        str(ENTRY / "eval_e3.py"),
                        *common,
                        "--split",
                        *args.splits,
                        "--n-boot",
                        "1000",
                        "--skip-existing",
                    ]
                )
                if args.upload:
                    result.append(
                        [
                            "gcloud",
                            "storage",
                            "rsync",
                            "--recursive",
                            f"runs/e3/{condition}__s{seed}",
                            f"gs://fme-team-bucket/runs/e3/{condition}__s{seed}",
                        ]
                    )
    return result


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=["prepare", "run"])
    ap.add_argument("--conditions", nargs="+", choices=CONDITIONS, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, choices=[0, 1, 2], required=True)
    ap.add_argument(
        "--splits", nargs="+", choices=["val", "test", "ood"], default=["val", "test", "ood"]
    )
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument(
        "--upload",
        action="store_true",
        help="after evaluation, sync ONLY each assigned run to the shared bucket",
    )
    args = ap.parse_args(argv)
    try:
        for field in ("conditions", "seeds", "splits"):
            if len(set(getattr(args, field))) != len(getattr(args, field)):
                raise ValueError(f"duplicate {field}")
        if args.phase == "prepare" and args.upload:
            raise ValueError("--upload is for the run phase only")
        plan = commands(args)
        print(
            f"E3 {args.phase}: {len(args.conditions) * len(args.seeds)} assigned runs", flush=True
        )
        for command in plan:
            print(shlex.join(command), flush=True)
        if args.plan_only:
            return
        root = Path(
            subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip()
        )
        if root.resolve() != Path.cwd().resolve():
            raise ValueError("run from repository root")
        dependency = (
            "origin/kc/e3-distillation-recipes"
            if args.phase == "prepare"
            else "origin/kw/e1-gold-rerun"
        )
        validated = json.loads((ENTRY / "VALIDATION.json").read_text())["dependencies_tested"][
            dependency
        ]
        current = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        if current != validated:
            raise ValueError(
                f"expected validated {dependency} commit {validated}; current HEAD is {current}. No branch was changed"
            )
        dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        if dirty:
            raise ValueError(
                "working tree is dirty; use external entry files and a clean dependency checkout"
            )
        env = os.environ.copy()
        # This script is part of the E3 sandbox. Read only the existing kc builders.
        if args.phase == "prepare":
            search = [str(root / "src"), str(root / "experiments/kc-e3")]
            if env.get("PYTHONPATH"):
                search.append(env["PYTHONPATH"])
            env["PYTHONPATH"] = os.pathsep.join(search)
        else:
            import torch

            from posbias import train as trainer

            if trainer.GRAD_SCALING != "mean" or trainer.MICRO_BATCH != 2:
                raise ValueError("wrong shared trainer settings")
            if not torch.cuda.is_available():
                raise ValueError("CUDA GPU required for formal training")
            # Check all assigned exports before starting the first expensive job.
            for condition in args.conditions:
                for seed in args.seeds:
                    table, info = load_export(
                        Path(f"data/e3_tables/{condition}__s{seed}.parquet"), condition, seed
                    )
                    tau = float(condition[-1]) if condition.startswith("soft-") else 1.0
                    validate(table, tau)
                    if info["pool_n_pairs"] != 8000:
                        raise ValueError("formal run requires the 8,000-pair E1 source pool")
        lock_path = (
            Path("data/e3_tables/.prepare.lock")
            if args.phase == "prepare"
            else Path("runs/e3/.pipeline.lock")
        )
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("another E3 pipeline is already using this checkout") from None
            for command in plan:
                print(f"Running: {shlex.join(command)}", flush=True)
                subprocess.run(command, env=env, check=True)
        print("All assigned commands completed successfully.", flush=True)
    except (ValueError, KeyError, FileNotFoundError, subprocess.CalledProcessError) as exc:
        ap.exit(2, f"E3 pipeline stopped: {exc}\n")


if __name__ == "__main__":
    main()
