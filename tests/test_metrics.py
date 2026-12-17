import math
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from posbias.core import ORDERS, Slot, to_slot
from posbias.metrics import (
    bootstrap_ci,
    compute_metrics,
    logit_decomposition,
    logit_table,
    matched_agreement,
)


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


# --- logit decomposition ---


def _logit_pres(shift, content, n=200, ties=0, seed=0):
    """m = lp_a - lp_b = shift + c in XY and shift - c in YX, where c = +content if the human
    preferred x, else -content. The last `ties` pairs get human_label TIE (and c = 0)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        h = "TIE" if i >= n - ties else str(rng.choice(["X", "Y"]))
        c = 0.0 if h == "TIE" else (content if h == "X" else -content)
        for o, m in (("XY", shift + c), ("YX", shift - c)):
            lp_b = -1.0 - rng.random()
            rows.append({"pair_id": f"p{i}", "prompt_id": f"q{i // 2}", "order": o,
                         "human_label": h, "lp_a": lp_b + m, "lp_b": lp_b})
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    ("shift", "content", "auc"),
    [(0.0, 1.0, 1.0), (1.5, 1.0, 1.0), (-2.0, 0.5, 1.0), (0.7, -1.0, 0.0), (0.7, 0.0, 0.5)],
)
def test_logit_decomposition_recovers_shift_and_content(shift, content, auc):
    t = logit_table(_logit_pres(shift, content))
    assert np.allclose(t["position"], shift)
    assert np.allclose(np.abs(t["content"]), abs(content))
    d = logit_decomposition(t)
    assert d["position_shift"] == pytest.approx(shift)
    assert d["content_sd"] == pytest.approx(abs(content), rel=0.1)
    if content:
        assert d["std_shift"] == pytest.approx(d["position_shift"] / d["content_sd"])
    assert d["content_auc"] == pytest.approx(auc)


def test_logit_decomposition_tie_labels_count_for_shift_not_auc():
    t = logit_table(_logit_pres(1.0, 1.0, ties=50))
    d = logit_decomposition(t)
    assert d["position_shift"] == pytest.approx(1.0)
    assert d["content_auc"] == pytest.approx(1.0)


def test_logit_decomposition_auc_matches_pairwise_count():
    rng = np.random.default_rng(4)
    t = pd.DataFrame({"h": rng.choice(["X", "Y"], 60), "position": 0.0,
                      "content": rng.integers(-3, 4, 60).astype(float)})  # many tied scores
    x, y = t.loc[t.h == "X", "content"].to_numpy(), t.loc[t.h == "Y", "content"].to_numpy()
    brute = ((x[:, None] > y[None]) + 0.5 * (x[:, None] == y[None])).mean()
    assert logit_decomposition(t)["content_auc"] == pytest.approx(brute)


def test_logit_decomposition_weights_equal_duplicated_rows():
    rng = np.random.default_rng(5)
    t = pd.DataFrame({"h": rng.choice(["X", "Y", "TIE"], 50), "position": rng.normal(size=50),
                      "content": rng.normal(size=50)})
    w = rng.integers(0, 4, 50)
    dup = logit_decomposition(t.loc[np.repeat(t.index, w)].reset_index(drop=True))
    weighted = logit_decomposition(t, w)
    batch = logit_decomposition(t, np.stack([w, np.ones(50)]))
    for k, v in dup.items():
        assert weighted[k] == pytest.approx(v)
        assert batch[k][0] == pytest.approx(v)
        assert batch[k][1] == pytest.approx(logit_decomposition(t)[k])


def test_logit_table_needs_both_orders():
    with pytest.raises(ValueError):
        logit_table(_logit_pres(0.0, 1.0, n=3).iloc[:-1])
    with pytest.raises(ValueError):
        logit_table(_logit_pres(0.0, 1.0, n=0))


A_HALF = {"perfect": 1, "always_first": 0.5, "always_second": 0.5, "always_wrong": 0,
          "always_tie": 0.5, "always_invalid": 0}


@pytest.mark.parametrize("name", A_HALF)
def test_a_half_scores_ties_as_half(name):
    assert compute_metrics(_pres(JUDGES[name][0]))["A_half"] == pytest.approx(A_HALF[name])


def test_a_half_equals_a_plus_half_tie_rate_on_decisive_labels():
    m = compute_metrics(_pres(lambda h, o: Slot.TIE if o == ORDERS[0] else to_slot(h, o)))
    assert m["A"] == pytest.approx(0.5)
    assert m["A_half"] == pytest.approx(m["A"] + 0.5 * m["tie_rate"])


@pytest.mark.parametrize(
    "lo, hi, gap, want",
    [
        (0.0, 0.05, 0.0, "matched"),
        (np.nextafter(-0.02, 0), 0.0, 0.5, "matched"),  # more decisive is allowed
        (-0.02, 0.0, 0.0, "inconclusive"),  # strict lower bound
        (-0.05, -0.021, 0.0, "inferior"),
        (-0.05, -0.02, 0.0, "inconclusive"),
        (0.0, 0.05, Fraction(-3, 100), "matched"),  # inclusive coverage tolerance
        (0.0, 0.05, Fraction(-31, 1000), "abstains_more"),
        (float("nan"), 0.0, 0.0, "undefined"),
    ],
)
def test_matched_agreement_rule(lo, hi, gap, want):
    assert matched_agreement(lo, hi, gap) == want
