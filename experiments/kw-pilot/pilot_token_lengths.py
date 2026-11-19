"""Pilot §13.1 item 1: token-length percentiles for the frozen pairs (no GPU needed).

Reads data/pairs_v1.parquet (already includes n_tokens_xy/n_tokens_yx from the student
tokenizer, BUILD_GUIDE §6.6) and writes percentile tables to reports/pilot.md.
"""

from __future__ import annotations

import pandas as pd

OUT = "reports/pilot.md"
PCTS = [0.5, 0.9, 0.95, 0.99, 1.0]


def main() -> None:
    pairs = pd.read_parquet("data/pairs_v1.parquet")
    pairs["max_tokens"] = pairs[["n_tokens_xy", "n_tokens_yx"]].max(axis=1)

    lines = ["# Pilot (BUILD_GUIDE.md §13.1)", "", "## 1. Token-length percentiles", ""]
    lines.append("Max judge-prompt tokens across both orders, by split/source (D2 limit = 2048).")
    lines.append("")
    lines.append("| Source | Split | N pairs | p50 | p90 | p95 | p99 | max |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for (source, split), g in pairs.groupby(["source", "split"]):
        q = g["max_tokens"].quantile(PCTS)
        lines.append(
            f"| {source} | {split} | {len(g)} | "
            f"{q[0.5]:.0f} | {q[0.9]:.0f} | {q[0.95]:.0f} | {q[0.99]:.0f} | {q[1.0]:.0f} |"
        )
    lines.append("")
    lines.append(f"Overall max: {pairs['max_tokens'].max():.0f} (D2 limit 2048; must be ≤ 2048).")
    lines.append("")

    with open(OUT, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()