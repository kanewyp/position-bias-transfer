"""Pairs and presentations (AGENT_BUILD_SPEC.md §6). Grow this as the real pipeline needs it.

Implemented: Arena loading (default scope D12: single-turn, complete, distinct responses, decisive
human vote), order-invariant IDs, dedup, prompt-grouped split, both-order expansion, a tiny offline
toy set. Still to add (slice S1): MT-Bench turn-1 loading + majority vote, MT-Bench overlap exclusion,
token-length filtering, frozen split file.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from typing import Any

import numpy as np
import pandas as pd

from posbias.core import ORDERS, Content

ARENA_DATASET = "lmsys/lmsys-arena-human-preference-55k"
PAIR_COLUMNS = ["pair_id", "prompt_id", "prompt", "response_x", "response_y", "human_label"]


def norm_text(text: str) -> str:
    """For hashing/matching only (never for prompting)."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip().lower()


def _sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def add_ids(df: pd.DataFrame) -> pd.DataFrame:
    """prompt_id from the prompt; pair_id invariant to swapping the two responses."""
    df = df.copy()
    df["prompt_id"] = [_sha1(norm_text(p))[:16] for p in df["prompt"]]
    df["pair_id"] = [
        _sha1(pid + "|" + "|".join(sorted([_sha1(norm_text(x)), _sha1(norm_text(y))])))[:16]
        for pid, x, y in zip(df["prompt_id"], df["response_x"], df["response_y"], strict=True)
    ]
    return df


def parse_turns(value: Any) -> list[Any] | None:
    """Arena fields arrive as lists, numpy arrays (via to_pandas) or JSON strings; None if bad."""
    if isinstance(value, (list, tuple, np.ndarray)):
        return list(value)
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, list) else None
    return None


def load_arena(n_pairs: int | None = None, dataset_id: str = ARENA_DATASET) -> pd.DataFrame:
    """Single-turn, complete, distinct, decisive Arena pairs; deterministic order by pair_id."""
    from datasets import load_dataset

    raw = load_dataset(dataset_id, split="train").to_pandas()
    rows = []
    for r in raw.itertuples(index=False):
        p, a, b = parse_turns(r.prompt), parse_turns(r.response_a), parse_turns(r.response_b)
        if not (p and a and b) or not (len(p) == len(a) == len(b) == 1):
            continue
        p, a, b = p[0], a[0], b[0]
        if not all(isinstance(t, str) and t.strip() for t in (p, a, b)):
            continue
        if norm_text(a) == norm_text(b) or r.winner_tie == 1:
            continue
        if r.winner_model_a + r.winner_model_b != 1:
            continue
        label = Content.X if r.winner_model_a == 1 else Content.Y
        rows.append({"prompt": p, "response_x": a, "response_y": b, "human_label": str(label)})
    df = add_ids(pd.DataFrame(rows))
    df = df.drop_duplicates("pair_id").sort_values("pair_id").reset_index(drop=True)
    return df[PAIR_COLUMNS].head(n_pairs) if n_pairs else df[PAIR_COLUMNS]


def split_by_prompt(
    pairs: pd.DataFrame, ratios: tuple[float, float, float] = (0.7, 0.1, 0.2), salt: str = "v1"
) -> pd.Series:
    """train/val/test by hashing prompt_id, so a prompt never appears in two splits."""
    cut_train, cut_val = ratios[0], ratios[0] + ratios[1]
    u = [int(_sha1(pid + "|" + salt), 16) % 10_000 / 10_000 for pid in pairs["prompt_id"]]
    return pd.Series(
        ["train" if x < cut_train else "val" if x < cut_val else "test" for x in u],
        index=pairs.index,
        name="split",
    )


def to_presentations(pairs: pd.DataFrame) -> pd.DataFrame:
    """One row per (pair, order): every pair appears as XY and as YX."""
    frames = [pairs.assign(order=str(o)) for o in ORDERS]
    return pd.concat(frames, ignore_index=True).sort_values(["pair_id", "order"], ignore_index=True)


def toy_pairs() -> pd.DataFrame:
    """Six hand-written pairs for offline demos and tests (no downloads)."""
    rows = [
        ("What is 2 + 2?", "4", "5", "X"),
        ("Capital of France?", "Berlin.", "Paris.", "Y"),
        ("Name a primary color.", "Red.", "Purple.", "X"),
        ("Translate 'hola' to English.", "Goodbye.", "Hello.", "Y"),
        ("Is water wet? One word.", "Yes.", "Banana.", "X"),
        ("Square root of 81?", "8", "9", "Y"),
    ]
    df = pd.DataFrame(rows, columns=["prompt", "response_x", "response_y", "human_label"])
    return add_ids(df)[PAIR_COLUMNS]
