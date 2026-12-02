"""E3 training tables (BUILD_GUIDE §9.1, §9.5-9.6, §9.8; E3_BUILD_PLAN "Shared code contract").

A training table has one row per (pair_id, order) with target_probs over (FIRST, SECOND, TIE),
in that index order (the same as lp_a/lp_b/lp_c and as experiments/kw-e1/training_table.py),
plus tau, treated, and the prompt/responses/human label the trainer and metrics need.

E1 parity (E3_BUILD_PLAN "E1 parity"): every hard-label E3 table is a subset of the exact E1
Text pool, read from runs/e1/text__s*/train_table.parquet, with targets copied unchanged. Soft(T)
tables (§9.3) keep that same pool and row order and change only target_probs and tau.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

from confidence import LP_COLUMNS, restricted_slot_probs, teacher_confidence
from posbias import metrics
from posbias.core import ORDERS, Content, Slot, to_content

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
TEACHER_TRAIN = "data/teacher_v1/train.parquet"
KEYS = ["pair_id", "order"]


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


def build_soft_table(pool: pd.DataFrame, teacher: pd.DataFrame, temperature: float) -> pd.DataFrame:
    """BUILD_GUIDE §9.3: the Soft(T) table for the E1 Text pool.

    target_probs = softmax([lp_a, lp_b, lp_c] / T) per presentation, from the frozen teacher's
    per-order train log-probs, in FIRST/SECOND/TIE order; tau = T; treated = False. Every other
    column, and the row order, is the pool's, so Soft trains on exactly the Text pairs.

    `pool` is the one-hot Text pool from load_text_pool; `teacher` is data/teacher_v1/train.parquet
    (extra teacher pairs are ignored). Raises if a pool row has no teacher score, a teacher key is
    duplicated, a log-prob is non-finite, or the teacher's constrained verdict differs from the
    saved Text target (which would mean the wrong teacher file)."""
    if not (np.isfinite(temperature) and temperature > 0):
        raise ValueError(f"temperature must be finite and positive, got {temperature}")
    assert_one_hot(pool)
    if teacher.duplicated(KEYS).any():
        raise ValueError("duplicate (pair_id, order) rows in teacher scores")
    scores = teacher[[*KEYS, *LP_COLUMNS.values(), "constrained_slot"]]
    merged = pool[KEYS].merge(scores, on=KEYS, how="left", validate="one_to_one", indicator=True)
    missing = int((merged["_merge"] != "both").sum())
    if missing:
        raise ValueError(f"{missing} pool rows have no teacher score")
    if not (merged["constrained_slot"].to_numpy() == target_slots(pool).to_numpy()).all():
        raise ValueError("teacher constrained verdicts differ from the Text targets")

    probs = restricted_slot_probs(merged, temperature)[[str(s) for s in SLOT_ORDER]].to_numpy()
    out = pool.copy()
    out["target_probs"] = list(probs)
    out["tau"] = float(temperature)
    out["treated"] = False
    validate_table(out)
    return out


def build_swapavg_table(pool: pd.DataFrame, teacher: pd.DataFrame, hard: bool) -> pd.DataFrame:
    """SwapAvg (docs/decisions.md 2026-12-02): Soft(T=1) targets averaged over the two orders.

    Per pair, p_x / p_y / p_tie are the teacher's T = 1 restricted probabilities averaged in content
    space (confidence.teacher_confidence, §11.3); each presentation gets them back in its own slots.
    The label position bias is therefore 0 by construction. Pairs, row order, tau = 1 and every
    other column are those of Soft-T1, so SwapAvg-soft differs from it only by the averaging.

    hard = True: one-hot of the averaged argmax, taken in CONTENT space. An exact p_x = p_y draw
    becomes TIE; an argmax over slots would turn it into FIRST in both orders."""
    table = build_soft_table(pool, teacher, 1.0)  # runs every key / score / verdict check
    used = teacher.loc[teacher["pair_id"].isin(set(pool["pair_id"]))]
    content = teacher_confidence(used).set_index("pair_id")[["p_x", "p_y", "p_tie"]]
    names = (str(Content.X), str(Content.Y), str(Content.TIE))
    probs = content.to_numpy(dtype=float)
    if hard:
        best = probs.argmax(axis=1)
        draw = np.isclose(probs[:, 0], probs[:, 1], rtol=0, atol=1e-9) & (best != 2)
        probs = np.eye(3)[np.where(draw, 2, best)]
    lookup = {
        pid: dict(zip(names, row, strict=True))
        for pid, row in zip(content.index, probs, strict=True)
    }
    table["target_probs"] = [
        np.array([lookup[pid][str(to_content(slot, order))] for slot in SLOT_ORDER])
        for pid, order in zip(table["pair_id"], table["order"], strict=True)
    ]
    validate_table(table)
    if hard:
        assert_one_hot(table)
    return table


def target_stats(table: pd.DataFrame) -> dict[str, float]:
    """Soft-target diagnostics for train_config.json: mean TIE probability (E3_BUILD_PLAN A: Soft
    keeps the teacher's tie mass) and mean top probability (how flat the targets are)."""
    probs = np.stack(table["target_probs"].to_numpy())
    return {
        "target_mean_p_tie": float(probs[:, SLOT_ORDER.index(Slot.TIE)].mean()),
        "target_mean_max_prob": float(probs.max(axis=1).mean()),
    }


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
