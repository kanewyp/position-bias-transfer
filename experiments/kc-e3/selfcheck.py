"""Hand-made fixtures with known answers for the E3 builders (E3_BUILD_PLAN A1/B1/B2/A3 checks).
experiments/ has no test requirement, so these run as a script and at the start of
02_build_hard_tables.py. Nothing here touches real data.

  uv run python experiments/kc-e3/selfcheck.py
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from confidence import assign_bins, fit_tercile_cuts, teacher_confidence
from subsets import jaccard, random_subset_pair_ids, swap_consistent_pair_ids
from training_table import label_metrics, restrict_to_pairs, validate_table

ONE_HOT = {"FIRST": [1.0, 0.0, 0.0], "SECOND": [0.0, 1.0, 0.0], "TIE": [0.0, 0.0, 1.0]}

# pair -> (teacher slot in XY, teacher slot in YX, human label, expected kept by SwapFilter)
SWAP_CASES = {
    "p_x_consistent": ("FIRST", "SECOND", "X", True),  # picks X both times
    "p_y_consistent": ("SECOND", "FIRST", "Y", True),  # picks Y both times
    "p_always_first": ("FIRST", "FIRST", "X", False),  # position-driven flip
    "p_always_second": ("SECOND", "SECOND", "Y", False),
    "p_double_tie": ("TIE", "TIE", "X", False),  # consistent, but not X or Y
    "p_one_tie": ("FIRST", "TIE", "X", False),
}


def _toy_table() -> pd.DataFrame:
    rows = []
    for pid, (s_xy, s_yx, human, _) in SWAP_CASES.items():
        for order, slot in (("XY", s_xy), ("YX", s_yx)):
            rows.append(
                {
                    "pair_id": pid,
                    "prompt_id": f"q_{pid}",
                    "prompt": "q",
                    "response_x": "x",
                    "response_y": "y",
                    "human_label": human,
                    "order": order,
                    "target_probs": ONE_HOT[slot],
                    "tau": 1.0,
                    "treated": False,
                }
            )
    return pd.DataFrame(rows)


def check_swapfilter() -> None:
    table = _toy_table()
    validate_table(table)
    kept = swap_consistent_pair_ids(table)
    assert kept == sorted(p for p, case in SWAP_CASES.items() if case[3]), kept
    sub = restrict_to_pairs(table, kept)
    lm = label_metrics(sub)
    assert lm["label_B_pos"] == 0.0 and lm["label_F_flip"] == 0.0, lm
    assert lm["label_A"] == 1.0, lm  # both kept pairs agree with their human label
    # the unfiltered toy table is first-biased: FIRST 5, SECOND 4, TIE 3 of 12 presentations
    assert math.isclose(label_metrics(table)["label_expected_B_pos"], 1 / 12)


def check_random_subset() -> None:
    pool = [f"p{i:03d}" for i in range(100)]
    a = random_subset_pair_ids(pool, 40, seed=0)
    assert a == random_subset_pair_ids(list(reversed(pool)), 40, seed=0)  # order-independent
    assert len(a) == len(set(a)) == 40 and set(a) <= set(pool)
    assert a != random_subset_pair_ids(pool, 40, seed=1)
    assert random_subset_pair_ids(pool, 0, seed=0) == []
    assert random_subset_pair_ids(pool, 100, seed=0) == pool
    assert math.isclose(jaccard(["a", "b"], ["b", "c"]), 1 / 3)
    assert math.isnan(jaccard([], []))


def check_confidence() -> None:
    def lp(p):  # log-probs whose restricted softmax is p (any shared offset cancels)
        return list(np.log(p) - 3.0)

    p1, p2 = [0.7, 0.2, 0.1], [0.3, 0.6, 0.1]  # FIRST/SECOND/TIE in XY, then in YX
    pres = pd.DataFrame(
        {
            "pair_id": ["a", "a"],
            "prompt_id": ["q", "q"],
            "order": ["XY", "YX"],
            "lp_a": [lp(p1)[0], lp(p2)[0]],
            "lp_b": [lp(p1)[1], lp(p2)[1]],
            "lp_c": [lp(p1)[2], lp(p2)[2]],
            "constrained_slot": ["FIRST", "SECOND"],
        }
    )
    row = teacher_confidence(pres).iloc[0]
    # pX = (0.7 + 0.6) / 2 = 0.65; pY = (0.2 + 0.3) / 2 = 0.25; pT = 0.1
    assert math.isclose(row.p_x, 0.65) and math.isclose(row.p_y, 0.25)
    assert math.isclose(row.p_tie, 0.1) and math.isclose(row.conf, 0.65)
    assert bool(row.swap_consistent)
    # the same pair with the rows listed in the other order gives the same answer
    flipped = teacher_confidence(pres.iloc[::-1]).iloc[0]
    assert math.isclose(flipped.conf, row.conf)

    cuts = fit_tercile_cuts(np.arange(1, 10))  # 1..9 -> cuts at 11/3 and 19/3
    assert np.allclose(cuts, [11 / 3, 19 / 3])
    bins = assign_bins([cuts[0] - 1e-9, cuts[0], cuts[1] - 1e-9, cuts[1]], cuts)
    assert list(bins) == ["low", "mid", "mid", "high"]


def run_all() -> None:
    check_swapfilter()
    check_random_subset()
    check_confidence()
    print("selfcheck: all fixtures passed")


if __name__ == "__main__":
    run_all()
