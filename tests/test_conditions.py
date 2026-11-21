"""Training tables (BUILD_GUIDE §9): Gold, and the E2 corruption invariants listed in §9.4."""

import numpy as np
import pandas as pd
import pytest

from posbias.conditions import (
    build_corrupted_table,
    build_gold_table,
    label_metrics,
    one_hot,
    selection_seed,
)
from posbias.core import to_slot

QS = (0.0, 0.25, 0.5, 0.75, 1.0)
SEEDS = (0, 1, 2)


def _pairs(n_decisive=101, n_tie=5, seed=0):
    rng = np.random.default_rng(seed)
    labels = list(rng.choice(["X", "Y"], size=n_decisive)) + ["TIE"] * n_tie
    rows = [
        {
            "pair_id": f"p{i:04d}",
            "prompt_id": f"q{i // 3}",
            "prompt": f"question {i}",
            "response_x": f"x{i}",
            "response_y": f"y{i}",
            "human_label": str(h),
        }
        for i, h in enumerate(labels)
    ]
    return pd.DataFrame(rows).sample(frac=1, random_state=seed)  # shuffled on purpose


def _gold(**kw):
    pairs = _pairs(**kw)
    return build_gold_table(pairs, len(pairs))


def _treated(table):
    return set(table.loc[table["treated"], "pair_id"])


def _changed(gold, table):
    """Boolean mask of rows whose target differs from Gold."""
    return np.array(
        [list(a) != list(b) for a, b in zip(gold["target_probs"], table["target_probs"], strict=True)]
    )


def _n_decisive(gold):
    return gold.loc[gold["human_label"] != "TIE", "pair_id"].nunique()


def test_one_hot():
    assert one_hot("FIRST") == [1.0, 0.0, 0.0]
    assert one_hot("SECOND") == [0.0, 1.0, 0.0]
    assert one_hot("TIE") == [0.0, 0.0, 1.0]


def test_gold_targets_are_human_slots_and_unbiased():
    gold = _gold()
    assert len(gold) == 2 * gold["pair_id"].nunique()
    for r in gold.itertuples(index=False):
        assert r.target_probs == one_hot(str(to_slot(r.human_label, r.order)))
    assert not gold["treated"].any() and (gold["tau"] == 1.0).all()
    lbl = label_metrics(gold)
    assert lbl["label_A"] == 1.0 and lbl["label_B_pos"] == 0.0 and lbl["label_F_flip"] == 0.0


def test_gold_uses_first_n_pairs_by_pair_id():
    pairs = _pairs()
    gold = build_gold_table(pairs, 10)
    assert sorted(gold["pair_id"].unique()) == sorted(pairs["pair_id"])[:10]


def test_selection_seed_is_deterministic_and_distinct():
    assert selection_seed(0) == selection_seed(0)
    assert len({selection_seed(s) for s in SEEDS}) == len(SEEDS)
    assert all(0 <= selection_seed(s) < 2**32 for s in SEEDS)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("q", QS)
def test_dir_and_noise_treat_the_same_pairs(q, seed):
    gold = _gold()
    d = build_corrupted_table(gold, q, seed, "dir")
    n = build_corrupted_table(gold, q, seed, "noise")
    assert _treated(d) == _treated(n)
    assert len(_treated(d)) == round(q * _n_decisive(gold))


@pytest.mark.parametrize("mode", ["dir", "noise"])
@pytest.mark.parametrize("seed", SEEDS)
def test_treated_sets_are_nested_across_q(mode, seed):
    gold = _gold()
    sets = [_treated(build_corrupted_table(gold, q, seed, mode)) for q in QS]
    for smaller, larger in zip(sets, sets[1:], strict=False):
        assert smaller < larger


def test_seeds_draw_different_treated_sets():
    gold = _gold()
    sets = [_treated(build_corrupted_table(gold, 0.5, s, "dir")) for s in SEEDS]
    assert sets[0] != sets[1] and sets[1] != sets[2]


@pytest.mark.parametrize("mode", ["dir", "noise"])
@pytest.mark.parametrize("q", QS)
def test_exactly_one_flipped_presentation_per_treated_pair(mode, q):
    gold = _gold()
    table = build_corrupted_table(gold, q, 0, mode)
    changed = _changed(gold, table)
    k = round(q * _n_decisive(gold))
    assert changed.sum() == k
    flips_per_pair = table.loc[changed].groupby("pair_id").size()
    assert set(flips_per_pair.index) == _treated(table)
    assert (flips_per_pair == 1).all()
    assert not changed[~table["treated"].to_numpy()].any()  # untreated rows keep Gold


@pytest.mark.parametrize("q", QS)
def test_directional_label_bias_is_k_over_n(q):
    gold = _gold()
    table = build_corrupted_table(gold, q, 0, "dir")
    k = round(q * _n_decisive(gold))
    n = gold["pair_id"].nunique()
    assert label_metrics(table)["label_B_pos"] == pytest.approx(k / n)
    treated_rows = table.loc[table["treated"], "target_probs"]
    assert all(list(t) == one_hot("FIRST") for t in treated_rows)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("q", QS)
def test_noise_label_bias_is_at_most_one_over_n(q, seed):
    gold = _gold()
    table = build_corrupted_table(gold, q, seed, "noise")
    n = gold["pair_id"].nunique()
    assert abs(label_metrics(table)["label_B_pos"]) <= 1 / n + 1e-12


def test_noise_sides_alternate_along_the_permutation():
    gold = _gold()
    table = build_corrupted_table(gold, 1.0, 0, "noise")
    sides = table.loc[table["treated"]].groupby("pair_id")["target_probs"].first()
    n_first = sum(list(t) == one_hot("FIRST") for t in sides)
    k = len(sides)
    assert n_first == (k + 1) // 2  # positions 0, 2, 4, ... -> FIRST


@pytest.mark.parametrize("mode", ["dir", "noise"])
def test_q0_is_exactly_gold(mode):
    gold = _gold()
    pd.testing.assert_frame_equal(build_corrupted_table(gold, 0.0, 0, mode), gold)


def test_tie_pairs_are_never_treated():
    gold = _gold()
    table = build_corrupted_table(gold, 1.0, 0, "dir")
    ties = table["human_label"] == "TIE"
    assert not table.loc[ties, "treated"].any()
    assert all(list(t) == one_hot("TIE") for t in table.loc[ties, "target_probs"])


def test_invalid_arguments_raise():
    gold = _gold()
    with pytest.raises(ValueError):
        build_corrupted_table(gold, 0.5, 0, "directional")
    with pytest.raises(ValueError):
        build_corrupted_table(gold, 1.5, 0, "dir")
