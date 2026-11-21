"""Build and check the E3 hard-label tables that need no teacher train scores (E3_BUILD_PLAN B1,
B2, B4): SwapFilter and the size-matched random control (rand-swapsize) for seeds 0-2, both
selected from the exact E1 Text pool with targets unchanged (E1 parity).

Writes nothing. The trainer will call these same builders and save train_table.parquet in each
run folder (BUILD_GUIDE §4.3). This script only proves the tables are right and prints the
diagnostics that will go into train_config.json.

  uv run python experiments/kc-e3/02_build_hard_tables.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

import selfcheck
from subsets import jaccard, random_subset_pair_ids, swap_consistent_pair_ids
from training_table import assert_one_hot, label_metrics, load_text_pool, restrict_to_pairs

SEEDS = (0, 1, 2)
STEPS, EFFECTIVE_BATCH = 500, 32  # E1 run configs (D4)


def build_swapfilter(pool: pd.DataFrame) -> pd.DataFrame:
    return restrict_to_pairs(pool, swap_consistent_pair_ids(pool))


def build_rand_swapsize(pool: pd.DataFrame, m: int, seed: int) -> pd.DataFrame:
    return restrict_to_pairs(pool, random_subset_pair_ids(pool["pair_id"], m, seed))


def _targets_unchanged(sub: pd.DataFrame, pool: pd.DataFrame) -> bool:
    ref = pool.set_index(["pair_id", "order"]).loc[
        list(zip(sub["pair_id"], sub["order"], strict=True))
    ]
    return np.array_equal(
        np.stack(sub["target_probs"].to_numpy()), np.stack(ref["target_probs"].to_numpy())
    )


def _summary(table: pd.DataFrame, swap_ids: set[str]) -> dict:
    ids = set(table["pair_id"])
    return {
        "n_pairs": len(ids),
        "n_rows": len(table),
        "epochs": STEPS * EFFECTIVE_BATCH / len(table),
        "jaccard_with_swapfilter": jaccard(ids, swap_ids),
        **label_metrics(table),
    }


def main() -> None:
    selfcheck.run_all()

    pairs = pd.read_parquet("data/pairs_v1.parquet")
    pool = load_text_pool(pairs)
    print(
        f"E1 Text pool: {pool['pair_id'].nunique()} pairs, {len(pool)} rows, identical across seeds"
    )

    swap = build_swapfilter(pool)
    swap_ids = set(swap["pair_id"])
    m = len(swap_ids)
    lm = label_metrics(swap)
    assert lm["label_B_pos"] == 0.0 and lm["label_F_flip"] == 0.0, lm
    assert lm["label_tie_rate"] == 0.0, lm
    assert_one_hot(swap)
    assert _targets_unchanged(swap, pool)
    assert swap_consistent_pair_ids(swap) == sorted(swap_ids)  # filtering is idempotent

    report = {"text_pool": _summary(pool, swap_ids), "swapfilter": _summary(swap, swap_ids)}
    rand_sets = {}
    for seed in SEEDS:
        rand = build_rand_swapsize(pool, m, seed)
        again = build_rand_swapsize(pool, m, seed)
        assert rand.equals(again), f"rand-swapsize s{seed} is not reproducible"
        assert rand["pair_id"].nunique() == m and len(rand) == 2 * m
        assert_one_hot(rand)
        assert _targets_unchanged(rand, pool)
        rand_sets[seed] = set(rand["pair_id"])
        report[f"rand-swapsize__s{seed}"] = _summary(rand, swap_ids)
    assert len({frozenset(s) for s in rand_sets.values()}) == len(SEEDS), (
        "seeds gave identical sets"
    )

    print(json.dumps(report, indent=2))
    print(
        "\nAll checks passed. SwapFilter is the same set for every seed; "
        "rand-swapsize differs per seed."
    )


if __name__ == "__main__":
    main()
