"""Teacher confidence for H2 (BUILD_GUIDE §11.3; E3_BUILD_PLAN A3).

Per presentation: restricted probabilities at T = 1, softmax([lp_a, lp_b, lp_c]). The verdict
tokens A/B/C map to slots through posbias.core.VERDICT_TO_SLOT, and slots map to content
(X / Y / TIE) through posbias.core.to_content. Per pair, the content probabilities are averaged
over the two orders, and conf = max(pX, pY, pTIE). This equals §11.3's formulas
pX = ½[p_XY(FIRST) + p_YX(SECOND)], pY = ½[p_XY(SECOND) + p_YX(FIRST)],
pT = ½[p_XY(TIE) + p_YX(TIE)].

Tercile cut points are fit on the teacher's validation pairs before any training and then only
applied to other splits. Bin rule: low if conf < c1; mid if c1 <= conf < c2; high if conf >= c2.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from posbias.core import VERDICT_TO_SLOT, Content, Slot, to_content

LP_COLUMNS = {"A": "lp_a", "B": "lp_b", "C": "lp_c"}
CONTENT_COLUMNS = {Content.X: "p_x", Content.Y: "p_y", Content.TIE: "p_tie"}
BIN_LABELS = ("low", "mid", "high")


def restricted_slot_probs(pres: pd.DataFrame, temperature: float = 1.0) -> pd.DataFrame:
    """softmax([lp_a, lp_b, lp_c] / T) per presentation, as columns FIRST / SECOND / TIE
    (BUILD_GUIDE §8.1: the full-vocabulary normalizer cancels)."""
    letters = list(LP_COLUMNS)
    lps = pres[[LP_COLUMNS[v] for v in letters]].to_numpy(dtype=float)
    if not np.isfinite(lps).all():
        raise ValueError("non-finite teacher log-probs")
    z = lps / temperature
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p = p / p.sum(axis=1, keepdims=True)
    cols = {str(VERDICT_TO_SLOT[v]): p[:, i] for i, v in enumerate(letters)}
    return pd.DataFrame(cols, index=pres.index)


def teacher_confidence(pres: pd.DataFrame) -> pd.DataFrame:
    """One row per pair: pair_id, prompt_id, p_x, p_y, p_tie (order-averaged content-space
    probabilities), conf = max of the three, and swap_consistent, the §11.3 extra stratum:
    the teacher's constrained verdicts pick the same X or Y in both orders."""
    if pres.duplicated(["pair_id", "order"]).any():
        raise ValueError("duplicate (pair_id, order) rows in teacher presentations")
    slot_p = restricted_slot_probs(pres)
    rows = pd.DataFrame({"pair_id": pres["pair_id"], "order": pres["order"]})
    for col in CONTENT_COLUMNS.values():
        rows[col] = 0.0
    for slot in (Slot.FIRST, Slot.SECOND, Slot.TIE):
        content = [to_content(slot, o) for o in pres["order"]]
        for c, col in CONTENT_COLUMNS.items():
            mask = np.array([x is c for x in content])
            rows.loc[mask, col] += slot_p.loc[mask, str(slot)]
    counts = rows.groupby("pair_id")["order"].nunique()
    if (counts != 2).any():
        raise ValueError(f"{int((counts != 2).sum())} pairs lack one of the two orders")
    out = rows.groupby("pair_id")[list(CONTENT_COLUMNS.values())].mean()
    out["conf"] = out.max(axis=1)

    picked = [
        str(to_content(s, o)) for s, o in zip(pres["constrained_slot"], pres["order"], strict=True)
    ]
    wide = pd.DataFrame({"pair_id": pres["pair_id"], "order": pres["order"], "c": picked}).pivot(
        index="pair_id", columns="order", values="c"
    )
    out["swap_consistent"] = (wide["XY"] == wide["YX"]) & wide["XY"].isin(["X", "Y"])
    out["prompt_id"] = pres.drop_duplicates("pair_id").set_index("pair_id")["prompt_id"]
    return out.reset_index()[
        ["pair_id", "prompt_id", "p_x", "p_y", "p_tie", "conf", "swap_consistent"]
    ]


def fit_tercile_cuts(conf: pd.Series | np.ndarray) -> list[float]:
    """Cut points c1 < c2 at the 1/3 and 2/3 quantiles (numpy's default linear interpolation)."""
    c1, c2 = np.quantile(np.asarray(conf, dtype=float), [1 / 3, 2 / 3])
    if not c1 < c2:
        raise ValueError(f"degenerate tercile cuts {c1}, {c2}")
    return [float(c1), float(c2)]


def assign_bins(conf: pd.Series | np.ndarray, cuts: list[float]) -> np.ndarray:
    """low if conf < c1; mid if c1 <= conf < c2; high if conf >= c2."""
    conf = np.asarray(conf, dtype=float)
    c1, c2 = cuts
    return np.where(conf < c1, "low", np.where(conf < c2, "mid", "high"))
