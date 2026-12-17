"""Fit the H2 teacher-confidence tercile cut points on validation (BUILD_GUIDE §11.3)
and save them to data/teacher_v1/conf_bins.json before any E3 training.

Reads only the frozen teacher's E1 outputs. The test split is used only to report how many test
pairs fall in each bin under the saved val cut points; nothing is fit on test (§16 pitfall 7).
data/ is git-ignored, so upload the JSON to the team bucket afterwards.

  uv run python experiments/e3_training_tables/01_conf_bins.py            # refuses to overwrite
  uv run python experiments/e3_training_tables/01_conf_bins.py --overwrite
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from confidence import BIN_LABELS, assign_bins, fit_tercile_cuts, teacher_confidence
from posbias import core

TEACHER_DIR = Path("runs/e1/teacher__s0/eval")
OUT_PATH = Path("data/teacher_v1/conf_bins.json")


def _git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _bin_counts(bins: np.ndarray) -> dict[str, int]:
    return {b: int((bins == b).sum()) for b in BIN_LABELS}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if OUT_PATH.exists() and not args.overwrite:
        raise SystemExit(f"{OUT_PATH} exists; pass --overwrite to replace it")

    val_path = TEACHER_DIR / "val" / "presentations.parquet"
    val = teacher_confidence(pd.read_parquet(val_path))
    cuts = fit_tercile_cuts(val["conf"])
    val_bins = assign_bins(val["conf"], cuts)

    result = {
        "cut_points": cuts,
        "rule": "low if conf < c1; mid if c1 <= conf < c2; high if conf >= c2",
        "definition": (
            "T=1 restricted softmax over lp_a/lp_b/lp_c per presentation; mapped to content "
            "with posbias.core.to_content; averaged over XY and YX; conf = max(pX, pY, pTIE) "
            "(BUILD_GUIDE §11.3)"
        ),
        "fit_on": str(val_path),
        "n_val_pairs": len(val),
        "val_bin_counts": _bin_counts(val_bins),
        "val_swap_consistent_rate": float(val["swap_consistent"].mean()),
        "prompt_version": core.PROMPT_VERSION,
        "git_sha": _git_sha(),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    test_path = TEACHER_DIR / "test" / "presentations.parquet"
    if test_path.exists():
        test = teacher_confidence(pd.read_parquet(test_path))
        result["test_bin_counts_under_val_cuts"] = _bin_counts(assign_bins(test["conf"], cuts))
        result["n_test_pairs"] = len(test)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print(f"\nWrote {OUT_PATH}. Upload it to the team bucket (data/ is git-ignored).")


if __name__ == "__main__":
    main()
