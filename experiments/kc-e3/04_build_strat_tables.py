"""Build and check the E3 difficulty-matched control, strat-swapsize (E3_BUILD_PLAN B; BUILD_GUIDE
§9.7), for seeds 0-2, selected from the exact E1 Text pool with targets unchanged (E1 parity).

Strata are teacher-confidence quintiles (§11.3 measure on the frozen teacher's train scores) x
terciles of |len(response_x) - len(response_y)| in characters, with cut points fit on the
8,000-pair pool. In each stratum the control samples as many pairs as SwapFilter kept there.

Writes nothing. The trainer will call these same builders and save train_table.parquet in each
run folder (BUILD_GUIDE §4.3). This script only proves the tables are right and prints the
diagnostics that will go into train_config.json: cut points, per-stratum counts, Jaccard overlap
with SwapFilter (§9.7), label metrics, and a balance table comparing SwapFilter, this control and
rand-swapsize on confidence and length difference.

  uv run python experiments/kc-e3/04_build_strat_tables.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

import selfcheck
from subsets import (
    difficulty_strata,
    jaccard,
    random_subset_pair_ids,
    stratified_subset_pair_ids,
    swap_consistent_pair_ids,
)
from training_table import (
    TEACHER_TRAIN,
    assert_one_hot,
    label_metrics,
    load_text_pool,
    restrict_to_pairs,
)

SEEDS = (0, 1, 2)
STEPS, EFFECTIVE_BATCH = 500, 32  # E1 run configs (D4)


def _targets_unchanged(sub: pd.DataFrame, pool: pd.DataFrame) -> bool:
    ref = pool.set_index(["pair_id", "order"]).loc[
        list(zip(sub["pair_id"], sub["order"], strict=True))
    ]
    return np.array_equal(
        np.stack(sub["target_probs"].to_numpy()), np.stack(ref["target_probs"].to_numpy())
    )


def _balance(ids: set[str], strata: pd.DataFrame) -> dict:
    """Mean difficulty covariates and per-confidence-quintile shares of a pair set."""
    rows = strata.loc[strata["pair_id"].isin(ids)]
    shares = np.bincount(rows["conf_bin"], minlength=5) / len(rows)
    return {
        "mean_conf": float(rows["conf"].mean()),
        "mean_len_diff": float(rows["len_diff"].mean()),
        "conf_quintile_shares": [round(float(s), 4) for s in shares],
    }


def main() -> None:
    selfcheck.run_all()

    pairs = pd.read_parquet("data/pairs_v1.parquet")
    pool = load_text_pool(pairs)
    teacher = pd.read_parquet(TEACHER_TRAIN)
    strata, cuts = difficulty_strata(pool, teacher)
    assert len(strata) == pool["pair_id"].nunique()

    swap_ids = set(swap_consistent_pair_ids(pool))
    m = len(swap_ids)
    # SwapFilter from the saved Text targets equals the teacher's own swap-consistency flag
    assert swap_ids == set(strata.loc[strata["teacher_swap_consistent"], "pair_id"])

    strata = strata.assign(in_swap=strata["pair_id"].isin(swap_ids))
    per_stratum = strata.groupby("stratum").agg(
        n=("pair_id", "size"), m_swapfilter=("in_swap", "sum")
    )
    assert (per_stratum["m_swapfilter"] <= per_stratum["n"]).all()
    swap_counts = per_stratum["m_swapfilter"]
    stratum_of = strata.set_index("pair_id")["stratum"]

    report: dict = {
        **cuts,
        "per_stratum": {
            int(s): {"n": int(r.n), "m_swapfilter": int(r.m_swapfilter)}
            for s, r in per_stratum.iterrows()
        },
        "pairs_in_fully_kept_strata": int(
            per_stratum.loc[per_stratum["n"] == per_stratum["m_swapfilter"], "n"].sum()
        ),
        "balance": {"text_pool": _balance(set(strata["pair_id"]), strata)},
    }
    report["balance"]["swapfilter"] = _balance(swap_ids, strata)

    strat_sets = {}
    for seed in SEEDS:
        ids = stratified_subset_pair_ids(strata, swap_ids, seed)
        again = stratified_subset_pair_ids(strata, swap_ids, seed)
        assert ids == again, f"s{seed} not reproducible"
        table = restrict_to_pairs(pool, ids)
        assert table["pair_id"].nunique() == m and len(table) == 2 * m
        counts = stratum_of.loc[ids].value_counts().reindex(swap_counts.index, fill_value=0)
        assert np.array_equal(counts.to_numpy(), swap_counts.to_numpy()), f"s{seed}: counts differ"
        assert_one_hot(table)
        assert _targets_unchanged(table, pool)
        strat_sets[seed] = set(ids)
        report[f"strat-swapsize__s{seed}"] = {
            "n_pairs": m,
            "n_rows": len(table),
            "epochs": STEPS * EFFECTIVE_BATCH / len(table),
            "jaccard_with_swapfilter": jaccard(ids, swap_ids),
            "overlap_with_swapfilter": len(set(ids) & swap_ids),
            **label_metrics(table),
        }
        report["balance"][f"strat-swapsize__s{seed}"] = _balance(set(ids), strata)
        rand_ids = set(random_subset_pair_ids(pool["pair_id"], m, seed))
        report["balance"][f"rand-swapsize__s{seed}"] = _balance(rand_ids, strata)
    assert len({frozenset(s) for s in strat_sets.values()}) == len(SEEDS), (
        "seeds gave identical sets"
    )

    print(json.dumps(report, indent=2))
    print(
        "\nAll checks passed. strat-swapsize matches SwapFilter's count in every stratum and "
        "differs per seed. Note its overlap with SwapFilter (§9.7 asks to record it)."
    )


if __name__ == "__main__":
    main()
