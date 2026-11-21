"""E3 training tables (BUILD_GUIDE §9.1, §9.5-9.6, §9.8; E3_BUILD_PLAN "Shared code contract").

A training table has one row per (pair_id, order) with target_probs over (FIRST, SECOND, TIE),
in that index order (the same as lp_a/lp_b/lp_c and as experiments/kw-e1/training_table.py),
plus tau, treated, and the prompt/responses/human label the trainer and metrics need.

E1 parity (E3_BUILD_PLAN "E1 parity"): every hard-label E3 table is a subset of the exact E1
Text pool, read from runs/e1/text__s*/train_table.parquet, with targets copied unchanged.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

from posbias import metrics
from posbias.core import ORDERS, Slot

SLOT_ORDER = (Slot.FIRST, Slot.SECOND, Slot.TIE)  # index 0/1/2 of target_probs
REQUIRED_COLUMNS = [
    "pair_id",
    "prompt_id",
    "prompt",
    "response_x",
    "response_y",
    "human_label",
    "order",
    "target_probs",
    "tau",
    "treated",
]
E1_TEXT_TABLES = [f"runs/e1/text__s{s}/train_table.parquet" for s in (0, 1, 2)]


def validate_table(table: pd.DataFrame) -> None:
    """Raise if the table breaks the contract: missing columns, duplicate or missing
    (pair_id, order) rows, targets that are not a length-3 probability vector, or a tau that is
    not one finite positive value."""
    missing = [c for c in REQUIRED_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"training table is missing columns {missing}")
    if table.duplicated(["pair_id", "order"]).any():
        raise ValueError("duplicate (pair_id, order) rows")
    if not set(table["order"]).issubset({str(o) for o in ORDERS}):
        raise ValueError(f"unexpected order values {sorted(set(table['order']))}")
    per_pair = table.groupby("pair_id")["order"].nunique()
    if (per_pair != len(ORDERS)).any():
        raise ValueError(f"{int((per_pair != len(ORDERS)).sum())} pairs lack one of the orders")
    probs = np.stack(table["target_probs"].to_numpy())
    if probs.ndim != 2 or probs.shape[1] != len(SLOT_ORDER):
        raise ValueError(f"target_probs must have length {len(SLOT_ORDER)}")
    if not np.isfinite(probs).all() or (probs < 0).any():
        raise ValueError("target_probs must be finite and non-negative")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("target_probs rows must sum to 1")
    taus = table["tau"].unique()
    if len(taus) != 1 or not np.isfinite(taus[0]) or taus[0] <= 0:
        raise ValueError(f"tau must be one finite positive value, got {taus}")


def target_slots(table: pd.DataFrame) -> pd.Series:
    """Argmax target as a slot string (FIRST/SECOND/TIE): the verdict used for label metrics
    (§9.8) and for SwapFilter's consistency test (§9.5)."""
    idx = np.stack(table["target_probs"].to_numpy()).argmax(axis=1)
    return pd.Series([str(SLOT_ORDER[i]) for i in idx], index=table.index, name="target_slot")


def assert_one_hot(table: pd.DataFrame) -> None:
    """Hard-label tables (Text, SwapFilter, controls) must be exactly one-hot with tau = 1."""
    probs = np.stack(table["target_probs"].to_numpy())
    if not (np.isin(probs, (0.0, 1.0)).all() and (probs.sum(axis=1) == 1.0).all()):
        raise ValueError("hard-label table has non one-hot targets")
    if set(table["tau"]) != {1.0}:
        raise ValueError("hard-label table must have tau = 1")


def load_text_pool(
    pairs: pd.DataFrame,
    n_pairs: int = 8_000,
    text_table_paths: Sequence[str] = tuple(E1_TEXT_TABLES),
) -> pd.DataFrame:
    """The exact E1 Text training table, with responses joined back in.

    Checks (E3_BUILD_PLAN "Inputs and settings"):
      - the E1 Text tables for all seeds have identical keys, targets and tau;
      - their pairs are exactly the first n_pairs train pairs in pair_id order (BUILD_GUIDE §6.3);
      - prompt_id / prompt / human_label agree with the frozen pairs file.
    E1 dropped response_x/response_y when saving, so they are joined from pairs_v1 by pair_id.
    """
    tables = [pd.read_parquet(p) for p in text_table_paths]
    ref = tables[0].sort_values(["pair_id", "order"]).reset_index(drop=True)
    for path, other in zip(text_table_paths[1:], tables[1:], strict=True):
        other = other.sort_values(["pair_id", "order"]).reset_index(drop=True)
        same_keys = ref[["pair_id", "order"]].equals(other[["pair_id", "order"]])
        same_targets = np.array_equal(
            np.stack(ref["target_probs"].to_numpy()), np.stack(other["target_probs"].to_numpy())
        )
        if not (same_keys and same_targets and ref["tau"].equals(other["tau"])):
            raise ValueError(f"{path} differs from {text_table_paths[0]}")

    expected = pairs.loc[pairs["split"] == "train"].sort_values("pair_id").head(n_pairs)["pair_id"]
    if set(ref["pair_id"]) != set(expected) or ref["pair_id"].nunique() != n_pairs:
        raise ValueError(f"E1 Text pool is not the first {n_pairs} train pairs by pair_id")

    frozen = pairs.set_index("pair_id")
    for col in ("prompt_id", "prompt", "human_label"):
        if not (ref[col].to_numpy() == frozen.loc[ref["pair_id"], col].to_numpy()).all():
            raise ValueError(f"E1 Text table column {col} disagrees with the frozen pairs")

    pool = ref.merge(
        pairs[["pair_id", "response_x", "response_y"]],
        on="pair_id",
        how="left",
        validate="many_to_one",
    )
    if pool[["response_x", "response_y"]].isna().any().any():
        raise ValueError("responses missing after joining the frozen pairs")
    validate_table(pool)
    assert_one_hot(pool)
    return pool


def restrict_to_pairs(table: pd.DataFrame, pair_ids: Iterable[str]) -> pd.DataFrame:
    """Rows of `table` for exactly these pairs (both orders), targets unchanged.
    Raises if any requested pair is not in the table."""
    wanted = set(pair_ids)
    unknown = wanted - set(table["pair_id"])
    if unknown:
        raise ValueError(f"{len(unknown)} requested pairs are not in the pool")
    out = table.loc[table["pair_id"].isin(wanted)].sort_values(["pair_id", "order"])
    out = out.reset_index(drop=True)
    validate_table(out)
    if out["pair_id"].nunique() != len(wanted):
        raise ValueError("subset size does not match the requested pair count")
    return out


def label_metrics(table: pd.DataFrame) -> dict[str, float]:
    """BUILD_GUIDE §9.8: posbias.metrics on the argmax target as the verdict, plus the expected
    label bias mean(p_FIRST - p_SECOND) (equal to label B_pos for one-hot targets).
    Keys label_B_pos / label_A / label_F_flip match the E1 trainer's train_config.json."""
    point = metrics.compute_metrics(table.assign(target_slot=target_slots(table)), "target_slot")
    probs = np.stack(table["target_probs"].to_numpy())
    return {
        "label_B_pos": point["B_pos"],
        "label_A": point["A"],
        "label_F_flip": point["F_flip"],
        "label_tie_rate": point["tie_rate"],
        "label_decisive_pair_coverage": point["decisive_pair_coverage"],
        "label_expected_B_pos": float((probs[:, 0] - probs[:, 1]).mean()),
    }
