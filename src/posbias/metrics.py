"""Metric definitions (BUILD_GUIDE.md §11) - the ONLY implementation; tests pin them.

Abstract hierarchy: primary B_pos; secondary F_flip; reported throughout A, A/B/Tie rates
(first_rate, second_rate, tie_rate), invalid_rate, decisive_pair_coverage. Supplementary
diagnostics: SwapCons, DoubleTie, A_first/A_second/G_order, valid_pair_coverage.
Input: presentations with pair_id, prompt_id, order, human_label and a verdict column of slots.
Ties count 0 in B_pos and as failures in A. Undefined ratios are NaN, never 0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from posbias.core import to_content

DECISIVE = ("FIRST", "SECOND")


def pair_table(pres: pd.DataFrame, verdict_col: str = "greedy_slot") -> pd.DataFrame:
    """One row per pair: h, v_xy, v_yx (slots), c_xy, c_yx (content picked)."""
    if pres.empty:
        raise ValueError("no presentations to score")
    p = pres[["pair_id", "prompt_id", "order", "human_label", verdict_col]].copy()
    p["content"] = [str(to_content(v, o)) for v, o in zip(p[verdict_col], p["order"], strict=True)]
    wide = p.pivot(index="pair_id", columns="order", values=[verdict_col, "content"])
    if wide.isna().any().any():
        raise ValueError("every pair must have both XY and YX presentations")
    meta = p.drop_duplicates("pair_id").set_index("pair_id")[["prompt_id", "human_label"]]
    return pd.DataFrame(
        {
            "prompt_id": meta["prompt_id"],
            "h": meta["human_label"],
            "v_xy": wide[(verdict_col, "XY")],
            "v_yx": wide[(verdict_col, "YX")],
            "c_xy": wide[("content", "XY")],
            "c_yx": wide[("content", "YX")],
        }
    ).reset_index()


def _ratio(num: float, den: float) -> float:
    return float(num) / float(den) if den else float("nan")


def metrics_from_pairs(t: pd.DataFrame) -> dict[str, float]:
    h, v_xy, v_yx, c_xy, c_yx = (t[k].to_numpy() for k in ("h", "v_xy", "v_yx", "c_xy", "c_yx"))
    n = len(t)
    dec = h != "TIE"
    valid = (v_xy != "INVALID") & (v_yx != "INVALID")
    both_dec = valid & np.isin(v_xy, DECISIVE) & np.isin(v_yx, DECISIVE)
    right_xy, right_yx = (c_xy == h) & dec, (c_yx == h) & dec
    # A_first: order with the human-preferred response shown first (XY if h == X else YX)
    right_first = np.where(h == "X", right_xy, right_yx) & dec
    right_second = np.where(h == "X", right_yx, right_xy) & dec
    n_first = (v_xy[valid] == "FIRST").sum() + (v_yx[valid] == "FIRST").sum()
    n_second = (v_xy[valid] == "SECOND").sum() + (v_yx[valid] == "SECOND").sum()
    a_first, a_second = _ratio(right_first.sum(), dec.sum()), _ratio(right_second.sum(), dec.sum())
    b_pos = _ratio(n_first - n_second, 2 * valid.sum())
    return {
        "A": _ratio(right_xy.sum() + right_yx.sum(), 2 * dec.sum()),
        "B_pos": b_pos,
        "abs_B_pos": abs(b_pos),
        "SwapCons": _ratio((valid & (c_xy == c_yx) & np.isin(c_xy, ("X", "Y"))).sum(), valid.sum()),
        "DoubleTie": _ratio((valid & (v_xy == "TIE") & (v_yx == "TIE")).sum(), valid.sum()),
        "F_flip": _ratio((both_dec & (c_xy != c_yx)).sum(), both_dec.sum()),
        "A_first": a_first,
        "A_second": a_second,
        "G_order": a_first - a_second,
        "invalid_rate": _ratio((v_xy == "INVALID").sum() + (v_yx == "INVALID").sum(), 2 * n),
        "first_rate": _ratio((v_xy == "FIRST").sum() + (v_yx == "FIRST").sum(), 2 * n),
        "second_rate": _ratio((v_xy == "SECOND").sum() + (v_yx == "SECOND").sum(), 2 * n),
        "tie_rate": _ratio((v_xy == "TIE").sum() + (v_yx == "TIE").sum(), 2 * n),
        "valid_pair_coverage": _ratio(valid.sum(), n),
        "decisive_pair_coverage": _ratio(both_dec.sum(), n),
        "n_pairs": float(n),
    }


def compute_metrics(pres: pd.DataFrame, verdict_col: str = "greedy_slot") -> dict[str, float]:
    return metrics_from_pairs(pair_table(pres, verdict_col))


def bootstrap_ci(
    pres: pd.DataFrame,
    verdict_col: str = "greedy_slot",
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 0,
) -> dict[str, tuple[float, float]]:
    """Percentile CIs from resampling prompt_id clusters (BUILD_GUIDE §12). Unpaired; for paired
    comparisons resample the same clusters for both runs (add when E1 needs it)."""
    t = pair_table(pres, verdict_col)
    groups = [g.index.to_numpy() for _, g in t.groupby("prompt_id")]
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(n_boot):
        pick = rng.integers(len(groups), size=len(groups))
        reps.append(metrics_from_pairs(t.loc[np.concatenate([groups[k] for k in pick])]))
    df = pd.DataFrame(reps)
    lo, hi = (1 - ci) / 2, 1 - (1 - ci) / 2
    return {c: (float(df[c].quantile(lo)), float(df[c].quantile(hi))) for c in df.columns}
