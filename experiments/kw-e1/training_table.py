"""Training tables for E1's Gold and Text conditions (BUILD_GUIDE §9.1-9.2). A training table has
one row per (pair, order) with a one-hot target_probs over (FIRST, SECOND, TIE) -- index 0/1/2,
matching the A/B/C verdict-token order used everywhere else in this repo (lp_a/lp_b/lp_c).
"""

from __future__ import annotations

import pandas as pd

from posbias.core import Slot, to_slot
from posbias.data import to_presentations

SLOT_INDEX = {str(Slot.FIRST): 0, str(Slot.SECOND): 1, str(Slot.TIE): 2}


def _one_hot(slot: str) -> list[float]:
    vec = [0.0, 0.0, 0.0]
    vec[SLOT_INDEX[slot]] = 1.0
    return vec


def build_gold_table(pairs: pd.DataFrame, n_pairs: int) -> pd.DataFrame:
    """Gold: target = the human label converted to this presentation's slot (BUILD_GUIDE §9.2)."""
    subset = pairs.sort_values("pair_id").head(n_pairs)
    pres = to_presentations(subset)
    slots = [str(to_slot(row.human_label, row.order)) for row in pres.itertuples(index=False)]
    return pres.assign(target_probs=[_one_hot(s) for s in slots], tau=1.0, treated=False)


def build_text_table(pairs: pd.DataFrame, n_pairs: int, teacher_labels_path: str) -> pd.DataFrame:
    """Text: target = the teacher's constrained_slot (argmax over A/B/C) for this presentation
    (BUILD_GUIDE §9.2). Requires teacher_labels_path to already cover these pairs (§8.4)."""
    subset = pairs.sort_values("pair_id").head(n_pairs)
    pres = to_presentations(subset)
    teacher = pd.read_parquet(teacher_labels_path)[["pair_id", "order", "constrained_slot"]]
    merged = pres.merge(teacher, on=["pair_id", "order"], how="left", validate="one_to_one")
    missing = int(merged["constrained_slot"].isna().sum())
    if missing:
        raise ValueError(
            f"{missing} presentations have no teacher label in {teacher_labels_path}; "
            "was n_pairs <= the teacher-labeled train set (12,000 pairs)?"
        )
    return merged.assign(
        target_probs=[_one_hot(s) for s in merged["constrained_slot"]], tau=1.0, treated=False
    ).drop(columns="constrained_slot")