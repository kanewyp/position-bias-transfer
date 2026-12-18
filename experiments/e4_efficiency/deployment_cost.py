"""Deployment cost per 1M judgments from measured E4 timings (CPU only).

A judgment = one pair judged in both orders (2 presentations), the unit the report uses.
  batched:     cost = rate * (E4 seconds per presentation * 2) * 1e6 / 3600
               from runs/e4_formal_20261125/result/summary.csv (2,000 presentations per run,
               vLLM max_num_seqs 32, mean input 706 tokens, one L4), i.e. 100% GPU utilisation.
  interactive: cost = rate * (mean batch-size-1 judgment latency) * 1e6 / 3600 / utilisation
               from results/submission_extras/latency/<model>/latency.json, if measured.
Writes results/submission_extras/deployment_cost.json.

  uv run python experiments/e4_efficiency/deployment_cost.py [--rate 0.71] [--utilisation 1.0]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

SUMMARY = Path("runs/e4_formal_20261125/result/summary.csv")
FALLBACK = Path("reports/e4_summary.csv")
LATENCY = Path("results/submission_extras/latency")
OUT = Path("results/submission_extras/deployment_cost.json")
PRESENTATIONS_PER_RUN = 2000


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rate", type=float, default=0.71, help="USD per L4 GPU-hour (on-demand, assumed)")
    ap.add_argument("--utilisation", type=float, default=1.0,
                    help="share of paid GPU time spent serving (interactive only)")
    args = ap.parse_args()
    summary = pd.read_csv(SUMMARY if SUMMARY.is_file() else FALLBACK)
    result = {"assumptions": {
        "rate_usd_per_gpu_hour": args.rate, "gpu": "1x NVIDIA L4 (24 GB), on-demand",
        "judgment": "one pair judged in both orders (2 presentations)",
        "batched": "E4 offline throughput: vLLM 0.34.0, bf16, max_num_seqs 32, "
                   "max_num_batched_tokens 4096, mean input 706 tokens (p95 1,329), one output "
                   "token; GPU fully utilised; excludes model load, idle time and storage",
        "interactive": f"one request at a time (batch size 1), utilisation {args.utilisation}",
        "source": str(SUMMARY if SUMMARY.is_file() else FALLBACK),
    }, "models": {}}
    for row in summary.itertuples(index=False):
        sec_per_judgment = row.seconds_mean / PRESENTATIONS_PER_RUN * 2
        entry = {
            "batched_seconds_per_judgment": sec_per_judgment,
            "batched_usd_per_1m_judgments": args.rate * sec_per_judgment * 1e6 / 3600,
        }
        lat = LATENCY / row.model / "latency.json"
        if lat.is_file():
            ms = json.loads(lat.read_text())["per_judgment_ms"]["mean"]
            entry["interactive_mean_ms_per_judgment"] = ms
            entry["interactive_usd_per_1m_judgments"] = (
                args.rate * ms / 1000 * 1e6 / 3600 / args.utilisation)
        else:
            entry["interactive_usd_per_1m_judgments"] = None
        result["models"][row.model] = entry
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    for name, e in result["models"].items():
        inter = e["interactive_usd_per_1m_judgments"]
        print(f"{name:11s} batched ${e['batched_usd_per_1m_judgments']:7.2f} per 1M judgments"
              f"  interactive {'not measured' if inter is None else f'${inter:.2f}'}")


if __name__ == "__main__":
    main()
