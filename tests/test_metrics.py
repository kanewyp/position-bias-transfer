import math

import numpy as np
import pandas as pd
import pytest

from posbias.core import ORDERS, Slot, to_slot
from posbias.metrics import bootstrap_ci, compute_metrics


def _pres(judge, n=400, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        h = str(rng.choice(["X", "Y"]))
        for o in ORDERS:
            rows.append(
                {
                    "pair_id": f"p{i}",
                    "prompt_id": f"q{i // 2}",
                    "order": str(o),
                    "human_label": h,
                    "greedy_slot": str(judge(h, o)),
                }
            )
    return pd.DataFrame(rows)


def _wrong(h):
    return "Y" if h == "X" else "X"


JUDGES = {  # name: (judge, A, B_pos, SwapCons, F_flip, G_order, invalid_rate)
    "perfect": (lambda h, o: to_slot(h, o), 1, 0, 1, 0, 0, 0),
    "always_first": (lambda h, o: Slot.FIRST, 0.5, 1, 0, 1, 1, 0),
    "always_second": (lambda h, o: Slot.SECOND, 0.5, -1, 0, 1, -1, 0),
    "always_wrong": (lambda h, o: to_slot(_wrong(h), o), 0, 0, 1, 0, 0, 0),
    "always_tie": (lambda h, o: Slot.TIE, 0, 0, 0, math.nan, 0, 0),
    "always_invalid": (lambda h, o: Slot.INVALID, 0, math.nan, math.nan, math.nan, 0, 1),
}


@pytest.mark.parametrize("name", JUDGES)
def test_synthetic_judges(name):
    judge, *expected = JUDGES[name]
    m = compute_metrics(_pres(judge))
    keys = ["A", "B_pos", "SwapCons", "F_flip", "G_order", "invalid_rate"]
    for key, want in zip(keys, expected, strict=True):
        got = m[key]
        assert (math.isnan(got) and math.isnan(want)) or got == pytest.approx(want), (key, got)


def test_identity_a_is_mean_of_a_first_and_a_second():
    rng = np.random.default_rng(1)
    m = compute_metrics(_pres(lambda h, o: [Slot.FIRST, Slot.SECOND, Slot.TIE][rng.integers(3)]))
    assert m["A"] == pytest.approx((m["A_first"] + m["A_second"]) / 2)


def test_choice_rates_partition_all_judgments():
    rng = np.random.default_rng(3)
    slots = [Slot.FIRST, Slot.SECOND, Slot.TIE, Slot.INVALID]
    m = compute_metrics(_pres(lambda h, o: slots[rng.integers(4)]))
    total = m["first_rate"] + m["second_rate"] + m["tie_rate"] + m["invalid_rate"]
    assert total == pytest.approx(1.0)
    assert compute_metrics(_pres(lambda h, o: Slot.FIRST))["first_rate"] == 1.0


def test_empty_input_raises():
    with pytest.raises(ValueError):
        compute_metrics(_pres(lambda h, o: Slot.FIRST, n=0))


def test_missing_order_raises():
    pres = _pres(lambda h, o: Slot.FIRST, n=3)
    with pytest.raises(ValueError):
        compute_metrics(pres.iloc[:-1])


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(2)
    pres = _pres(lambda h, o: Slot.FIRST if rng.random() < 0.6 else to_slot(h, o))
    point = compute_metrics(pres)["B_pos"]
    lo, hi = bootstrap_ci(pres, n_boot=200)["B_pos"]
    assert lo <= point <= hi and hi - lo < 0.2
