"""Training tables for the trained conditions (BUILD_GUIDE §9).

Gold logic is copied from experiments/e1_transmission/training_table.py (left unchanged) so that E2 and
later slices can import it (§4.2); E2's corruption rule (§9.4) is new here.

A training table has one row per (pair, order): the pair columns, `order`, `target_probs`
(list[3] over FIRST, SECOND, TIE -- the same index order as lp_a/lp_b/lp_c), `tau` and `treated`.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from posbias import metrics
from posbias.core import Slot, to_slot
from posbias.data import to_presentations

SLOT_INDEX = {str(Slot.FIRST): 0, str(Slot.SECOND): 1, str(Slot.TIE): 2}
SLOTS = (str(Slot.FIRST), str(Slot.SECOND), str(Slot.TIE))
CORRUPTION_MODES = ("dir", "noise")


def one_hot(slot: str) -> list[float]:
    vec = [0.0, 0.0, 0.0]
    vec[SLOT_INDEX[str(slot)]] = 1.0
    return vec


def build_gold_table(pairs: pd.DataFrame, n_pairs: int) -> pd.DataFrame:
    """Gold: target = the human label converted to this presentation's slot (BUILD_GUIDE §9.2),
    on the first n_pairs pairs in pair_id order (§6.3, nested across N)."""
    subset = pairs.sort_values("pair_id").head(n_pairs)
    pres = to_presentations(subset)
    slots = [str(to_slot(row.human_label, row.order)) for row in pres.itertuples(index=False)]
    return pres.assign(target_probs=[one_hot(s) for s in slots], tau=1.0, treated=False)


def selection_seed(seed: int) -> int:
    """E2's selection seed, kept separate from the training seed (BUILD_GUIDE §9.4, pitfall 4)."""
    return int(hashlib.sha1(f"select|{seed}".encode()).hexdigest(), 16) % 2**32


def build_corrupted_table(gold: pd.DataFrame, q: float, seed: int, mode: str) -> pd.DataFrame:
    """E2 corruption of a Gold table (BUILD_GUIDE §9.4, exact algorithm).

    D = sorted decisive pair_ids; perm = rng(selection_seed(seed)).permutation(D);
    treated = perm[:round(q * |D|)], nested across q. A treated pair at permutation position j
    gets target FIRST in both orders (mode "dir") or side[j] = FIRST if j is even else SECOND in
    both orders (mode "noise"). Every other row keeps its Gold target, so both modes flip exactly
    one of the two presentations of every treated pair.
    """
    if mode not in CORRUPTION_MODES:
        raise ValueError(f"mode must be one of {CORRUPTION_MODES}, got {mode!r}")
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q must be in [0, 1], got {q}")
    decisive = gold.loc[gold["human_label"].isin(["X", "Y"]), "pair_id"]
    d = np.array(sorted(decisive.unique()))
    perm = np.random.default_rng(selection_seed(seed)).permutation(d)
    k = round(q * len(d))
    position = {pid: j for j, pid in enumerate(perm[:k])}

    targets, treated = [], []
    for row in gold.itertuples(index=False):
        j = position.get(row.pair_id)
        if j is None:
            targets.append(list(row.target_probs))
            treated.append(False)
            continue
        side = str(Slot.FIRST) if (mode == "dir" or j % 2 == 0) else str(Slot.SECOND)
        targets.append(one_hot(side))
        treated.append(True)
    return gold.assign(target_probs=targets, treated=treated)


def label_metrics(table: pd.DataFrame) -> dict[str, float]:
    """BUILD_GUIDE §9.8: label-side B_pos / A / F_flip with the argmax target as the verdict,
    plus the expected B_pos = mean(p_FIRST - p_SECOND) (equal to B_pos for one-hot targets)."""
    probs = np.stack(table["target_probs"].to_numpy())
    pres = table.assign(greedy_slot=[SLOTS[i] for i in probs.argmax(axis=1)])
    point = metrics.compute_metrics(pres, "greedy_slot")
    return {
        "label_B_pos": point["B_pos"],
        "label_A": point["A"],
        "label_F_flip": point["F_flip"],
        "label_expected_B_pos": float((probs[:, 0] - probs[:, 1]).mean()),
    }
