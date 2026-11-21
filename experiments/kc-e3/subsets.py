"""E3 pair selection (BUILD_GUIDE §9.4-9.7): SwapFilter and the size-matched random control.

Selection randomness is separate from training randomness (BUILD_GUIDE §16 pitfall 4). The
selection generator is built exactly as in §9.4: sel = int(sha1(f"select|{seed}"), 16) % 2**32,
used for the random subset as §9.6 specifies.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable

import numpy as np
import pandas as pd

from posbias.core import Content, to_content
from training_table import target_slots


def selection_rng(seed: int) -> np.random.Generator:
    """A fresh selection generator for a seed, exactly as BUILD_GUIDE §9.4 defines `sel`."""
    sel = int(hashlib.sha1(f"select|{seed}".encode()).hexdigest(), 16) % 2**32
    return np.random.default_rng(sel)


def swap_consistent_pair_ids(table: pd.DataFrame) -> list[str]:
    """BUILD_GUIDE §9.5: keep pair i iff the teacher's verdicts in the two orders pick the same
    response, and that response is X or Y (not TIE).

    The teacher verdict per presentation is the argmax target. For Text tables that is the
    teacher's constrained_slot (§9.2). Slots go to content only through posbias.core.to_content,
    so no order logic lives here. Returns pair_ids in sorted order."""
    content = [
        str(to_content(slot, order))
        for slot, order in zip(target_slots(table), table["order"], strict=True)
    ]
    wide = table.assign(content=content).pivot(index="pair_id", columns="order", values="content")
    if wide.isna().any().any():
        raise ValueError("every pair needs both orders to test swap consistency")
    decisive = wide["XY"].isin([str(Content.X), str(Content.Y)])
    keep = decisive & (wide["XY"] == wide["YX"])
    return sorted(wide.index[keep])


def random_subset_pair_ids(pool_pair_ids: Iterable[str], m: int, seed: int) -> list[str]:
    """BUILD_GUIDE §9.6: m pairs sampled uniformly without replacement from the pool, with the
    §9.4 selection generator. The pool is sorted first, so the result depends only on the
    pool's membership, m and seed. Returns pair_ids in sorted order."""
    pool = np.array(sorted(set(pool_pair_ids)))
    if not 0 <= m <= len(pool):
        raise ValueError(f"cannot sample {m} pairs from a pool of {len(pool)}")
    picked = selection_rng(seed).choice(len(pool), size=m, replace=False)
    return sorted(pool[picked].tolist())


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    """|A ∩ B| / |A ∪ B|; NaN if both are empty (BUILD_GUIDE §16 pitfall 11: NaN, not 0)."""
    a, b = set(a), set(b)
    union = a | b
    return len(a & b) / len(union) if union else float("nan")
