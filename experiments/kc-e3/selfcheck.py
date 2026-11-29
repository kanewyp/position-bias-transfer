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
from subsets import (
    assign_quantile_bins,
    difficulty_strata,
    jaccard,
    quantile_cuts,
    random_subset_pair_ids,
    stratified_subset_pair_ids,
    swap_consistent_pair_ids,
)
from training_table import (
    build_soft_table,
    label_metrics,
    restrict_to_pairs,
    target_slots,
    validate_table,
)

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


def _toy_teacher(table: pd.DataFrame, top: float = 0.7, rest: tuple = (0.2, 0.1)) -> pd.DataFrame:
    """Teacher scores agreeing with the toy table's one-hot targets: probability `top` on the
    target slot and `rest` on the other two (in FIRST/SECOND/TIE order), as log-probs with an
    offset that the restricted softmax must cancel."""
    rows = []
    for pid, order, target in zip(
        table["pair_id"], table["order"], table["target_probs"], strict=True
    ):
        k = int(np.argmax(target))
        p = list(rest)
        p.insert(k, top)
        lp = np.log(p) - 3.0
        slot = ("FIRST", "SECOND", "TIE")[k]
        rows.append(
            {
                "pair_id": pid,
                "order": order,
                "lp_a": lp[0],
                "lp_b": lp[1],
                "lp_c": lp[2],
                "constrained_slot": slot,
                "expected_p": p,
            }
        )
    return pd.DataFrame(rows)


def _raises(fn) -> bool:
    try:
        fn()
    except ValueError:
        return True
    return False


def check_soft() -> None:
    pool = _toy_table()
    teacher = _toy_teacher(pool)
    expected_t1 = np.stack(teacher["expected_p"].to_numpy())
    sqrt = np.sqrt(expected_t1)
    # softmax(log p / 2) is proportional to sqrt(p)
    expected_t2 = sqrt / sqrt.sum(axis=1, keepdims=True)

    tables = {t: build_soft_table(pool, teacher, t) for t in (1.0, 2.0, 4.0)}
    for t, soft in tables.items():
        validate_table(soft)
        # same rows, same order
        assert soft[["pair_id", "order"]].equals(pool[["pair_id", "order"]])
        for col in ("prompt_id", "prompt", "response_x", "response_y", "human_label"):
            assert soft[col].equals(pool[col]), col
        assert set(soft["tau"]) == {t} and not soft["treated"].any()
        probs = np.stack(soft["target_probs"].to_numpy())
        assert np.allclose(probs.sum(axis=1), 1.0)
        assert (target_slots(soft) == target_slots(pool)).all()  # dividing by T keeps the argmax
        point, ref = label_metrics(soft), label_metrics(pool)
        for key in ("label_B_pos", "label_A", "label_F_flip", "label_tie_rate"):
            assert point[key] == ref[key] or (math.isnan(point[key]) and math.isnan(ref[key])), key
    assert np.allclose(np.stack(tables[1.0]["target_probs"].to_numpy()), expected_t1)
    assert np.allclose(np.stack(tables[2.0]["target_probs"].to_numpy()), expected_t2)
    # higher T flattens every row: the top probability strictly decreases
    top = {t: np.stack(s["target_probs"].to_numpy()).max(axis=1) for t, s in tables.items()}
    assert (top[1.0] > top[2.0]).all() and (top[2.0] > top[4.0]).all()
    # expected label bias at T=1 by hand: p_FIRST - p_SECOND is 0.7 - 0.2 on FIRST-target rows,
    # 0.2 - 0.7 on SECOND-target rows and 0.2 - 0.1 on TIE-target rows
    first, second, tie = 5, 4, 3  # toy table counts (see check_swapfilter)
    by_hand = (first * 0.5 - second * 0.5 + tie * 0.1) / 12
    assert math.isclose(label_metrics(tables[1.0])["label_expected_B_pos"], by_hand)

    # extra teacher rows are ignored; rows listed in another order give the same table
    extra_rows = teacher.assign(pair_id=teacher["pair_id"] + "_extra")
    extra = pd.concat([teacher, extra_rows], ignore_index=True)
    shuffled = teacher.iloc[::-1].reset_index(drop=True)
    for other in (extra, shuffled):
        assert np.array_equal(
            np.stack(build_soft_table(pool, other, 2.0)["target_probs"].to_numpy()),
            np.stack(tables[2.0]["target_probs"].to_numpy()),
        )
    # every failure mode the builder promises to reject
    bad_lp = teacher.copy()
    bad_lp.loc[0, "lp_a"] = float("nan")
    wrong_verdict = teacher.copy()
    wrong_verdict.loc[0, "constrained_slot"] = (
        "TIE" if teacher.loc[0, "constrained_slot"] != "TIE" else "FIRST"
    )
    assert _raises(lambda: build_soft_table(pool, teacher.iloc[1:], 1.0))  # missing row
    assert _raises(lambda: build_soft_table(pool, pd.concat([teacher, teacher.iloc[:1]]), 1.0))
    assert _raises(lambda: build_soft_table(pool, bad_lp, 1.0))
    assert _raises(lambda: build_soft_table(pool, wrong_verdict, 1.0))
    assert _raises(lambda: build_soft_table(pool, teacher, 0.0))
    # the input pool must be the one-hot Text pool
    assert _raises(lambda: build_soft_table(tables[1.0], teacher, 1.0))


def _strata_fixture(n: int = 15) -> tuple[pd.DataFrame, pd.DataFrame]:
    """n pairs with known confidence and length difference. Pair i: the teacher gives X
    probability p_i in both orders (XY: [p, q, 0.05], YX: [q, p, 0.05], q = 0.95 - p), so
    conf_i = p_i; one response has 10 * ((7 * i) % n) extra characters (response_x for even i,
    response_y for odd i, so the length difference must be absolute), making the length ranks a
    permutation of the confidence ranks so the strata cross."""
    pool_rows, teacher_rows = [], []
    for i in range(n):
        pid, p = f"s{i:02d}", 0.5 + 0.4 * i / (n - 1)
        extra = 10 * ((7 * i) % n)
        for order, probs in (("XY", [p, 0.95 - p, 0.05]), ("YX", [0.95 - p, p, 0.05])):
            pool_rows.append(
                {
                    "pair_id": pid,
                    "order": order,
                    "response_x": "x" * (5 + (extra if i % 2 == 0 else 0)),
                    "response_y": "y" * (5 + (extra if i % 2 == 1 else 0)),
                }
            )
            lp = np.log(probs)
            teacher_rows.append(
                {
                    "pair_id": pid,
                    "prompt_id": f"q{i}",
                    "order": order,
                    "lp_a": lp[0],
                    "lp_b": lp[1],
                    "lp_c": lp[2],
                    "constrained_slot": ("FIRST", "SECOND", "TIE")[int(np.argmax(probs))],
                }
            )
    return pd.DataFrame(pool_rows), pd.DataFrame(teacher_rows)


def check_stratified() -> None:
    # quantile cut points and the shared boundary rule (a value equal to a cut goes up)
    assert np.allclose(quantile_cuts(np.arange(1, 10), 3), fit_tercile_cuts(np.arange(1, 10)))
    assert list(assign_quantile_bins([1.0, 2.0, 2.5, 3.0], [2.0, 3.0])) == [0, 1, 1, 2]
    assert _raises(lambda: quantile_cuts([1, 1, 1, 1, 2], 5))  # tied cuts would empty a bin

    pool, teacher = _strata_fixture()
    strata, cuts = difficulty_strata(pool, teacher)
    assert list(strata["pair_id"]) == sorted(strata["pair_id"]) and len(strata) == 15
    assert np.allclose(strata["conf"], [0.5 + 0.4 * i / 14 for i in range(15)])
    assert list(strata["len_diff"]) == [10 * ((7 * i) % 15) for i in range(15)]
    assert list(np.bincount(strata["conf_bin"])) == [3] * 5  # 15 distinct values -> 3 per quintile
    assert list(np.bincount(strata["len_bin"])) == [5] * 3
    assert (strata["stratum"] == strata["conf_bin"] * 3 + strata["len_bin"]).all()
    assert len(cuts["conf_quintile_cuts"]) == 4 and len(cuts["len_diff_tercile_cuts"]) == 2
    assert strata["teacher_swap_consistent"].all()  # every fixture pair picks X in both orders
    extra = teacher.assign(pair_id=teacher["pair_id"] + "_extra")
    again, _ = difficulty_strata(pool, pd.concat([teacher, extra], ignore_index=True))
    assert again.equals(strata)  # extra teacher pairs are ignored
    assert _raises(lambda: difficulty_strata(pool, teacher.iloc[2:]))  # a pool pair lacks scores

    # sampling: stratum 0 keeps 3 of 10, stratum 1 is kept whole (5 of 5), stratum 2 keeps none
    toy = pd.DataFrame(
        {
            "pair_id": [f"a{i}" for i in range(10)] + [f"b{i}" for i in range(5)] + ["c0", "c1"],
            "stratum": [0] * 10 + [1] * 5 + [2] * 2,
        }
    )
    swap = ["a1", "a4", "a7", "b0", "b1", "b2", "b3", "b4"]
    picked = stratified_subset_pair_ids(toy, swap, seed=0)
    counts = toy.set_index("pair_id").loc[picked, "stratum"].value_counts().to_dict()
    assert counts == {0: 3, 1: 5}, counts
    assert {f"b{i}" for i in range(5)} <= set(picked)  # a fully kept stratum is copied whole
    assert picked == sorted(picked) and len(set(picked)) == len(picked)
    assert picked == stratified_subset_pair_ids(toy.iloc[::-1], list(reversed(swap)), seed=0)
    draws = {tuple(stratified_subset_pair_ids(toy, swap, seed=s)) for s in range(5)}
    assert len(draws) > 1  # different seeds give different draws in the partial stratum
    assert _raises(lambda: stratified_subset_pair_ids(toy, [*swap, "zz"], seed=0))
    assert _raises(lambda: stratified_subset_pair_ids(pd.concat([toy, toy.iloc[:1]]), swap, 0))


def run_all() -> None:
    check_swapfilter()
    check_random_subset()
    check_confidence()
    check_soft()
    check_stratified()
    print("selfcheck: all fixtures passed")


if __name__ == "__main__":
    run_all()
