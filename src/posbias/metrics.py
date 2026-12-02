"""Metric definitions (BUILD_GUIDE.md §11) - the ONLY implementation; tests pin them.

Abstract hierarchy: primary B_pos; secondary F_flip; reported throughout A, A/B/Tie rates
(first_rate, second_rate, tie_rate), invalid_rate, decisive_pair_coverage. Supplementary
diagnostics: SwapCons, DoubleTie, A_first/A_second/G_order, valid_pair_coverage.
Exploratory (2026-11-28): logit_table / logit_decomposition split the verdict log-odds into
position and content components.
Input: presentations with pair_id, prompt_id, order, human_label and a verdict column of slots.
Ties count 0 in B_pos and as failures in A. A_half scores a TIE verdict 1/2 and is the agreement
score of the matched-agreement rule (`matched_agreement`). Undefined ratios are NaN, never 0.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pandas as pd

from posbias.core import to_content

DECISIVE = ("FIRST", "SECOND")
MATCH_MARGIN = 0.02  # non-inferiority margin on A_half
MATCH_COVERAGE = Fraction(3, 100)  # the treated model may abstain at most this much more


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
    tie_xy, tie_yx = (v_xy == "TIE") & dec, (v_yx == "TIE") & dec
    # A_first: order with the human-preferred response shown first (XY if h == X else YX)
    right_first = np.where(h == "X", right_xy, right_yx) & dec
    right_second = np.where(h == "X", right_yx, right_xy) & dec
    n_first = (v_xy[valid] == "FIRST").sum() + (v_yx[valid] == "FIRST").sum()
    n_second = (v_xy[valid] == "SECOND").sum() + (v_yx[valid] == "SECOND").sum()
    a_first, a_second = _ratio(right_first.sum(), dec.sum()), _ratio(right_second.sum(), dec.sum())
    b_pos = _ratio(n_first - n_second, 2 * valid.sum())
    return {
        "A": _ratio(right_xy.sum() + right_yx.sum(), 2 * dec.sum()),
        "A_half": _ratio(right_xy.sum() + right_yx.sum() + 0.5 * (tie_xy.sum() + tie_yx.sum()),
                         2 * dec.sum()),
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


def matched_agreement(lo90: float, hi90: float, coverage_gap) -> str:
    """Matched-agreement verdict for treated a vs reference b (final_report/METRICS.md section 8).

    lo90, hi90: two-sided 90% paired CI of A_half(a) - A_half(b); coverage_gap: coverage(a) -
    coverage(b), exact as a Fraction where available. Returns matched | inferior | inconclusive |
    abstains_more | undefined.
    """
    if any(not np.isfinite(float(x)) for x in (lo90, hi90, coverage_gap)):
        return "undefined"
    tol = MATCH_COVERAGE if isinstance(coverage_gap, Fraction) else float(MATCH_COVERAGE)
    if coverage_gap < -tol:
        return "abstains_more"
    if lo90 > -MATCH_MARGIN:
        return "matched"
    return "inferior" if hi90 < -MATCH_MARGIN else "inconclusive"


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


# --- Verdict log-odds decomposition (exploratory secondary analysis; docs/decisions.md 2026-11-28) ---


def logit_table(pres: pd.DataFrame) -> pd.DataFrame:
    """One row per pair from the verdict log-probs. m = lp_a - lp_b in each order (lp_c ignored).
    position = (m_xy + m_yx) / 2: preference for the first slot (content cancels), in logits.
    content = (m_xy - m_yx) / 2: preference for response x (position cancels), in logits."""
    if pres.empty:
        raise ValueError("no presentations to score")
    p = pres[["pair_id", "prompt_id", "order", "human_label"]].copy()
    p["m"] = pres["lp_a"].to_numpy(float) - pres["lp_b"].to_numpy(float)
    wide = p.pivot(index="pair_id", columns="order", values="m").reindex(columns=["XY", "YX"])
    if wide.isna().any().any():
        raise ValueError("every pair must have both XY and YX presentations")
    meta = p.drop_duplicates("pair_id").set_index("pair_id")[["prompt_id", "human_label"]]
    return pd.DataFrame(
        {
            "prompt_id": meta["prompt_id"],
            "h": meta["human_label"],
            "position": (wide["XY"] + wide["YX"]) / 2,
            "content": (wide["XY"] - wide["YX"]) / 2,
        }
    ).reset_index()


def logit_decomposition(t: pd.DataFrame, weights: np.ndarray | None = None) -> dict:
    """Summaries of a logit_table.
    position_shift: mean position component (0 = no slot preference; > 0 = first slot).
    content_sd: population SD of the content component (scale of content margins).
    std_shift: position_shift / content_sd, comparable across models whose logit scales differ.
    content_auc: P(content is larger on a pair the human gave to x than on one given to y), over
      decisive human labels, ties 1/2; 0.5 = no content signal, 1 = perfect ranking.
    weights: per-pair weights of shape (n,), or (B, n) for B bootstrap replicates (cluster draw
      counts expanded to pairs); with a 2-D weight matrix every value is an array of length B."""
    pos = t["position"].to_numpy(float)
    con = t["content"].to_numpy(float)
    h = t["h"].to_numpy()
    w = np.ones((1, len(t))) if weights is None else np.atleast_2d(np.asarray(weights, float))
    if w.shape[1] != len(t):
        raise ValueError("weights need one column per pair")
    total = w.sum(axis=1)
    mean_con = w @ con / total
    out = {
        "position_shift": w @ pos / total,
        "content_sd": np.sqrt(np.maximum(w @ con**2 / total - mean_con**2, 0.0)),
    }
    with np.errstate(invalid="ignore", divide="ignore"):
        out["std_shift"] = out["position_shift"] / out["content_sd"]
    dec = np.isin(h, ("X", "Y"))
    order = np.argsort(con[dec], kind="mergesort")
    s, is_x = con[dec][order], h[dec][order] == "X"
    wd = w[:, dec][:, order]
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]]) if len(s) else np.array([], int)
    if len(starts):
        wx = np.add.reduceat(wd * is_x, starts, axis=1)  # weight of x-preferred pairs per tie group
        wy = np.add.reduceat(wd * ~is_x, starts, axis=1)
        below = np.cumsum(wy, axis=1) - wy  # y-preferred weight strictly below each group
        num, den = (wx * (below + wy / 2)).sum(axis=1), wx.sum(axis=1) * wy.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out["content_auc"] = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    else:
        out["content_auc"] = np.full(len(w), np.nan)
    if weights is None or np.ndim(weights) == 1:
        return {k: float(v[0]) for k, v in out.items()}
    return out
