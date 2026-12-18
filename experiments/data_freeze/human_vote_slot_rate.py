"""Do Arena human voters prefer the response shown first? (CPU, reads data/pairs_v1.parquet.)

In the Arena pairs, response_x is Arena's model_a, shown on the left to the voter
(posbias.data keeps the original order). The share of decisive votes for x is therefore the
voters' first-slot rate; 0.5 means no slot preference. MT-Bench pairs are excluded: their x/y
order is sorted by model name, not the order the voters saw.

  uv run python experiments/data_freeze/human_vote_slot_rate.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("results/submission_extras/human_vote_slot_rate.csv")


def main() -> None:
    pairs = pd.read_parquet("data/pairs_v1.parquet")
    arena = pairs[pairs["source"].eq("arena") & pairs["human_label"].isin(["X", "Y"])]
    rows = []
    for split, group in [*arena.groupby("split"), ("all", arena)]:
        n = len(group)
        p = float(group["human_label"].eq("X").mean())
        half = 1.96 * np.sqrt(p * (1 - p) / n)
        rows.append({"split": split, "n_decisive": n, "share_for_first_shown": p,
                     "ci95_low": p - half, "ci95_high": p + half})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT, index=False)
    print(frame.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
