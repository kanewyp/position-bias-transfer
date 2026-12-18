"""Compute accounting from saved run metadata (CPU only, read-only; writes results/submission_extras/).

Sums wall-clock seconds recorded by every training run (train_config.json "seconds") and every
evaluation (eval/<split>/config.json "seconds"), collects peak training GPU memory (train_log.jsonl
"peak_mem_gb", PyTorch max allocated), and reports GPU-hours and an *estimated* cost at a stated
hourly rate. It does not read cloud billing; actual credits spent must come from the billing console.

  uv run python experiments/e4_efficiency/compute_accounting.py [--rate 0.71]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

RUNS = Path("runs")
OUT = Path("results/submission_extras")
EXPERIMENTS = ("e1", "e2", "e3")


def peak_memory(log: Path) -> float | None:
    peak = None
    with log.open() as f:
        for line in f:
            value = json.loads(line).get("peak_mem_gb")
            if value is not None:
                peak = value if peak is None else max(peak, value)
    return peak


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rate", type=float, default=0.71, help="USD per L4 GPU-hour (assumption)")
    args = ap.parse_args()

    train_rows, eval_rows = [], []
    for exp in EXPERIMENTS:
        for cfg in sorted((RUNS / exp).glob("*/train_config.json")):
            data = json.loads(cfg.read_text())
            log = cfg.with_name("train_log.jsonl")
            train_rows.append({
                "experiment": exp, "run": cfg.parent.name, "condition": data.get("condition"),
                "seed": data.get("seed"), "steps": data.get("steps"), "gpu": data.get("gpu"),
                "seconds": data["seconds"],
                "peak_mem_gb": peak_memory(log) if log.is_file() else None,
            })
        for cfg in sorted((RUNS / exp).glob("*/eval/*/config.json")):
            data = json.loads(cfg.read_text())
            eval_rows.append({
                "experiment": exp, "run": cfg.parents[2].name, "split": cfg.parent.name,
                "backend": data.get("backend"), "gpu": data.get("gpu"), "seconds": data.get("seconds"),
            })

    def hours(rows, exp=None):
        return sum(r["seconds"] for r in rows if exp in (None, r["experiment"]) and r["seconds"]) / 3600

    mems = [r["peak_mem_gb"] for r in train_rows if r["peak_mem_gb"] is not None]
    secs = sorted(r["seconds"] for r in train_rows)
    summary = {
        "source": "runs/{e1,e2,e3}/*/train_config.json, train_log.jsonl, eval/*/config.json",
        "rate_usd_per_gpu_hour_assumed": args.rate,
        "n_training_runs": len(train_rows),
        "n_evaluations": len(eval_rows),
        "n_evaluations_missing_seconds": sum(r["seconds"] is None for r in eval_rows),
        "training_gpu_hours": {e: hours(train_rows, e) for e in EXPERIMENTS} | {"total": hours(train_rows)},
        "evaluation_gpu_hours": {e: hours(eval_rows, e) for e in EXPERIMENTS} | {"total": hours(eval_rows)},
        "training_seconds_per_run": {"min": secs[0], "median": secs[len(secs) // 2], "max": secs[-1]},
        "training_peak_mem_gb": {"min": min(mems), "max": max(mems), "n_runs_with_log": len(mems)},
        "gpus_seen": sorted({r["gpu"] for r in train_rows + eval_rows if r["gpu"]}),
    }
    total = summary["training_gpu_hours"]["total"] + summary["evaluation_gpu_hours"]["total"]
    summary["logged_gpu_hours_total"] = total
    summary["estimated_cost_usd_at_rate"] = total * args.rate
    summary["notes"] = [
        "Wall-clock seconds of each job, which ran alone on one L4: a GPU-hour lower bound.",
        "Excludes teacher labelling of the training pool, the E4 benchmark, model loading outside the "
        "timed region, smoke tests, failed/restarted attempts, idle VM time and storage.",
        "peak_mem_gb is torch.cuda.max_memory_allocated during training, not nvidia-smi usage.",
        "The cost is an estimate at the stated rate, not a cloud bill.",
    ]

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "compute_accounting.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (OUT / "compute_per_run.csv").open("w") as f:
        f.write("kind,experiment,run,split,condition,seed,seconds,peak_mem_gb\n")
        for r in train_rows:
            f.write(f"train,{r['experiment']},{r['run']},,{r['condition']},{r['seed']},{r['seconds']},{r['peak_mem_gb']}\n")
        for r in eval_rows:
            f.write(f"eval,{r['experiment']},{r['run']},{r['split']},,,{r['seconds']},\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
