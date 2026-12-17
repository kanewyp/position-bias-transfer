"""E3 pair selection (BUILD_GUIDE §9.4-9.7): SwapFilter, the size-matched random control and the
difficulty-matched stratified control.

Selection randomness is separate from training randomness (BUILD_GUIDE §16 pitfall 4). The
selection generator is built exactly as in §9.4: sel = int(sha1(f"select|{seed}"), 16) % 2**32,
used for the random subset as §9.6 specifies and for the stratified subset as §9.7 specifies.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable

import numpy as np
import pandas as pd

from confidence import teacher_confidence
from posbias.core import Content, to_content
from training_table import target_slots

N_CONF_BINS = 5  # §9.7: teacher-confidence quintiles
N_LEN_BINS = 3  # §9.7: terciles of |len(response_x) - len(response_y)|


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


def quantile_cuts(values: pd.Series | np.ndarray, n_bins: int) -> list[float]:
    """n_bins - 1 cut points at the i / n_bins quantiles (numpy's default linear interpolation, as
    confidence.fit_tercile_cuts). Raises if two cuts coincide, which would leave a bin empty."""
    qs = np.quantile(np.asarray(values, dtype=float), np.arange(1, n_bins) / n_bins)
    if not (np.diff(qs) > 0).all():
        raise ValueError(f"degenerate quantile cuts {qs.tolist()}")
    return [float(q) for q in qs]


def assign_quantile_bins(values: pd.Series | np.ndarray, cuts: list[float]) -> np.ndarray:
    """Bin index 0 .. len(cuts): bin i holds cuts[i-1] <= value < cuts[i] (the same boundary rule
    as confidence.assign_bins: a value equal to a cut goes to the upper bin)."""
    return np.searchsorted(np.asarray(cuts), np.asarray(values, dtype=float), side="right")


def difficulty_strata(pool: pd.DataFrame, teacher: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """BUILD_GUIDE §9.7 strata for every pair of the training pool.

    Teacher confidence is the §11.3 order-averaged measure (confidence.teacher_confidence) on the
    frozen teacher's train scores; the length difference is |len(response_x) - len(response_y)|
    in characters. Quintile and tercile cut points are fit on the pool's own pairs (the N pairs
    §9.7 samples from); extra teacher pairs are ignored.

    Returns one row per pair, sorted by pair_id: pair_id, conf, len_diff, conf_bin (0-4),
    len_bin (0-2), stratum = conf_bin * N_LEN_BINS + len_bin, and teacher_swap_consistent (the
    teacher's own swap-consistency flag, for cross-checking SwapFilter); plus the cut points."""
    pool_ids = set(pool["pair_id"])
    scores = teacher.loc[teacher["pair_id"].isin(pool_ids)]
    conf = teacher_confidence(scores).set_index("pair_id")
    if set(conf.index) != pool_ids:
        raise ValueError(f"{len(pool_ids - set(conf.index))} pool pairs have no teacher scores")

    pairs = pool.drop_duplicates("pair_id").set_index("pair_id").sort_index()
    len_diff = (pairs["response_x"].str.len() - pairs["response_y"].str.len()).abs()
    out = pd.DataFrame(
        {
            "conf": conf["conf"].reindex(pairs.index),
            "len_diff": len_diff,
            "teacher_swap_consistent": conf["swap_consistent"].reindex(pairs.index),
        }
    )
    cuts = {
        "conf_quintile_cuts": quantile_cuts(out["conf"], N_CONF_BINS),
        "len_diff_tercile_cuts": quantile_cuts(out["len_diff"], N_LEN_BINS),
    }
    out["conf_bin"] = assign_quantile_bins(out["conf"], cuts["conf_quintile_cuts"])
    out["len_bin"] = assign_quantile_bins(out["len_diff"], cuts["len_diff_tercile_cuts"])
    out["stratum"] = out["conf_bin"] * N_LEN_BINS + out["len_bin"]
    out = out.reset_index()
    cols = ["pair_id", "conf", "len_diff", "conf_bin", "len_bin", "stratum"]
    return out[[*cols, "teacher_swap_consistent"]], cuts


def stratified_subset_pair_ids(
    strata: pd.DataFrame, swap_pair_ids: Iterable[str], seed: int
) -> list[str]:
    """BUILD_GUIDE §9.7: in each stratum s, sample m_s = SwapFilter's kept count in s, uniformly
    without replacement from all pool pairs in s, with the §9.4 selection generator.

    One generator per seed; strata are visited in increasing order and members sorted by pair_id,
    so the result depends only on stratum membership, the SwapFilter set and the seed. A stratum
    SwapFilter keeps whole is copied whole. Returns pair_ids in sorted order."""
    swap = set(swap_pair_ids)
    unknown = swap - set(strata["pair_id"])
    if unknown:
        raise ValueError(f"{len(unknown)} SwapFilter pairs are not in the strata")
    if strata["pair_id"].duplicated().any():
        raise ValueError("duplicate pair_id in strata")
    rng = selection_rng(seed)
    picked: list[str] = []
    for _, group in strata.groupby("stratum", sort=True):
        members = np.array(sorted(group["pair_id"]))
        m = int(np.isin(members, list(swap)).sum())
        picked.extend(members[rng.choice(len(members), size=m, replace=False)].tolist())
    return sorted(picked)


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    """|A ∩ B| / |A ∪ B|; NaN if both are empty (BUILD_GUIDE §16 pitfall 11: NaN, not 0)."""
    a, b = set(a), set(b)
    union = a | b
    return len(a & b) / len(union) if union else float("nan")
