"""Pairs and presentations (BUILD_GUIDE.md §6). Grow this as the real pipeline needs it.

Implemented: Arena loading (default scope D12: single-turn, complete, distinct responses, decisive
human vote), order-invariant IDs, dedup, prompt-grouped split, both-order expansion, a tiny offline
toy set; MT-Bench turn-1 loading + majority vote, overlap exclusion, token-length filtering, and
frozen pair assembly for slice S1.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import pandas as pd

from posbias.core import ASSISTANT_PREFIX, ORDERS, Content, Order, build_messages

ARENA_DATASET = "lmsys/lmsys-arena-human-preference-55k"
MTBENCH_DATASET = "lmsys/mt_bench_human_judgments"
PAIR_COLUMNS = ["pair_id", "prompt_id", "prompt", "response_x", "response_y", "human_label"]
FROZEN_COLUMNS = [
    *PAIR_COLUMNS,
    "split",
    "source",
    "n_tokens_xy",
    "n_tokens_yx",
    "n_votes",
]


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
        _pair_id(pid, x, y)
        for pid, x, y in zip(df["prompt_id"], df["response_x"], df["response_y"], strict=True)
    ]
    return df


def _pair_id(
    prompt_id: str, response_x: str, response_y: str, pair_identity: str | None = None
) -> str:
    response_hashes = sorted((_sha1(norm_text(response_x)), _sha1(norm_text(response_y))))
    identity = f"|{pair_identity}" if pair_identity else ""
    return _sha1(prompt_id + "|" + "|".join(response_hashes) + identity)[:16]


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


def prepare_arena(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Filter raw Arena rows into single-turn decisive pairs and return funnel counts."""
    counts = {
        "raw_rows": len(raw),
        "single_turn": 0,
        "complete": 0,
        "distinct": 0,
        "decisive": 0,
    }
    rows = []
    for r in raw.itertuples(index=False):
        p, a, b = parse_turns(r.prompt), parse_turns(r.response_a), parse_turns(r.response_b)
        if not (p is not None and a is not None and b is not None):
            continue
        if not (len(p) == len(a) == len(b) == 1):
            continue
        counts["single_turn"] += 1
        p, a, b = p[0], a[0], b[0]
        if not all(isinstance(t, str) and t.strip() for t in (p, a, b)):
            continue
        counts["complete"] += 1
        if norm_text(a) == norm_text(b):
            continue
        counts["distinct"] += 1
        if r.winner_tie == 1 or r.winner_model_a + r.winner_model_b != 1:
            continue
        counts["decisive"] += 1
        label = Content.X if r.winner_model_a == 1 else Content.Y
        rows.append(
            {
                "prompt": p,
                "response_x": a,
                "response_y": b,
                "human_label": str(label),
            }
        )

    df = add_ids(pd.DataFrame(rows, columns=["prompt", "response_x", "response_y", "human_label"]))
    resolved = []
    conflicts = 0
    for _, group in df.groupby("pair_id", sort=True):
        reference = group.iloc[0].copy()
        reference_x = norm_text(reference["response_x"])
        aligned_labels = []
        for row in group.itertuples(index=False):
            if norm_text(row.response_x) == reference_x:
                aligned_labels.append(row.human_label)
            else:
                aligned_labels.append(str(Content.Y if row.human_label == "X" else Content.X))
        if len(set(aligned_labels)) > 1:
            conflicts += 1
            continue
        reference["human_label"] = aligned_labels[0]
        resolved.append(reference)
    counts["conflicting_duplicate_groups"] = conflicts
    df = pd.DataFrame(resolved, columns=[*PAIR_COLUMNS])
    df = df.sort_values("pair_id").reset_index(drop=True)
    counts["deduplicated"] = len(df)
    return df[PAIR_COLUMNS], counts


def load_arena(n_pairs: int | None = None, dataset_id: str = ARENA_DATASET) -> pd.DataFrame:
    """Single-turn, complete, distinct, decisive Arena pairs; deterministic order by pair_id."""
    from datasets import load_dataset

    raw = load_dataset(dataset_id, split="train").to_pandas()
    df, _ = prepare_arena(raw)
    return df[PAIR_COLUMNS].head(n_pairs) if n_pairs else df[PAIR_COLUMNS]


def _first_message(conversation: Any, role: str) -> str | None:
    messages = parse_turns(conversation)
    if messages is None:
        return None
    aliases = {"user": {"user", "human"}, "assistant": {"assistant", "gpt"}}
    for message in messages:
        if not isinstance(message, dict):
            continue
        message_role = message.get("role", message.get("from"))
        content = message.get("content", message.get("value"))
        if message_role in aliases[role] and isinstance(content, str) and content.strip():
            return content
    return None


def prepare_mtbench(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Build turn-1 MT-Bench pairs with strict majority vote across annotators."""
    counts = {
        "raw_rows": len(raw),
        "turn_1": 0,
        "valid_annotations": 0,
        "aggregated_pairs": 0,
        "majority_decisive": 0,
        "tie_or_no_majority": 0,
        "inconsistent_groups": 0,
    }
    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for r in raw.itertuples(index=False):
        if r.turn != 1:
            continue
        counts["turn_1"] += 1
        prompt_a = _first_message(r.conversation_a, "user")
        prompt_b = _first_message(r.conversation_b, "user")
        response_a = _first_message(r.conversation_a, "assistant")
        response_b = _first_message(r.conversation_b, "assistant")
        model_a, model_b = r.model_a, r.model_b
        if not all(
            isinstance(value, str) and value.strip()
            for value in (prompt_a, prompt_b, response_a, response_b, model_a, model_b)
        ):
            continue
        if model_a == model_b or norm_text(prompt_a) != norm_text(prompt_b):
            continue
        winner = str(r.winner).strip().lower()
        if winner == "model_a":
            winner_model = model_a
        elif winner == "model_b":
            winner_model = model_b
        elif winner == "tie":
            winner_model = "tie"
        else:
            continue
        counts["valid_annotations"] += 1

        model_x, model_y = sorted((model_a, model_b), key=str.casefold)
        response_x, response_y = (
            (response_a, response_b) if model_a == model_x else (response_b, response_a)
        )
        vote = (
            str(Content.TIE)
            if winner_model == "tie"
            else str(Content.X if winner_model == model_x else Content.Y)
        )
        grouped[(str(r.question_id), model_x, model_y)].append(
            {
                "prompt": prompt_a,
                "response_x": response_x,
                "response_y": response_y,
                "vote": vote,
            }
        )

    rows = []
    for (question_id, _model_x, _model_y), votes_rows in sorted(grouped.items()):
        signatures = {
            tuple(norm_text(annotation[k]) for k in ("prompt", "response_x", "response_y"))
            for annotation in votes_rows
        }
        if len(signatures) != 1:
            counts["inconsistent_groups"] += 1
            continue
        counts["aggregated_pairs"] += 1
        votes = Counter(annotation["vote"] for annotation in votes_rows)
        n_votes = sum(votes.values())
        winner, vote_count = votes.most_common(1)[0]
        label = winner if vote_count > n_votes / 2 else str(Content.TIE)
        if label == str(Content.TIE):
            counts["tie_or_no_majority"] += 1
        else:
            counts["majority_decisive"] += 1
        annotation = votes_rows[0]
        prompt_id = f"mtb-q{question_id}"
        rows.append(
            {
                "prompt_id": prompt_id,
                "pair_id": _pair_id(
                    prompt_id,
                    annotation["response_x"],
                    annotation["response_y"],
                    pair_identity=f"{_model_x}|{_model_y}",
                ),
                "prompt": annotation["prompt"],
                "response_x": annotation["response_x"],
                "response_y": annotation["response_y"],
                "human_label": label,
                "n_votes": n_votes,
            }
        )
    pairs = pd.DataFrame(rows, columns=[*PAIR_COLUMNS, "n_votes"])
    return pairs.sort_values("pair_id").reset_index(drop=True), counts


def load_mtbench(dataset_id: str = MTBENCH_DATASET) -> pd.DataFrame:
    """Load the human turn-1 MT-Bench split and aggregate annotators by majority vote."""
    from datasets import load_dataset

    raw = load_dataset(dataset_id, split="human").to_pandas()
    pairs, _ = prepare_mtbench(raw)
    return pairs


def _character_ngrams(text: str, n: int = 5) -> set[str]:
    normalized = norm_text(text)
    if not normalized:
        return set()
    return {normalized[i : i + n] for i in range(max(1, len(normalized) - n + 1))}


def exclude_arena_overlaps(arena: pd.DataFrame, mtbench: pd.DataFrame) -> pd.DataFrame:
    """Drop Arena prompts matching MT-Bench by normalized text or frozen fuzzy thresholds."""
    mtbench_prompts = list(dict.fromkeys(norm_text(prompt) for prompt in mtbench["prompt"]))
    exact_prompts = set(mtbench_prompts)
    mtbench_grams = [_character_ngrams(prompt) for prompt in mtbench_prompts]
    gram_index: dict[str, list[int]] = defaultdict(list)
    for candidate, grams in enumerate(mtbench_grams):
        for gram in grams:
            gram_index[gram].append(candidate)
    mtbench_sizes = [len(grams) for grams in mtbench_grams]
    keep = []
    for prompt in arena["prompt"]:
        normalized = norm_text(prompt)
        grams = _character_ngrams(normalized)
        overlap = False
        if normalized and normalized in exact_prompts:
            overlap = True
        elif grams:
            intersections = Counter(
                candidate
                for gram in grams
                for candidate in gram_index.get(gram, ())
            )
            size = len(grams)
            for candidate, intersection in intersections.items():
                other_size = mtbench_sizes[candidate]
                if not other_size:
                    continue
                jaccard = intersection / (size + other_size - intersection)
                containment = intersection / min(size, other_size)
                if jaccard >= 0.6 or containment >= 0.8:
                    overlap = True
                    break
        keep.append(not overlap)
    return arena.loc[keep].reset_index(drop=True)


def add_token_lengths(pairs: pd.DataFrame, tokenizer: Any) -> pd.DataFrame:
    """Count complete judge-prompt tokens in each order, including the forced assistant prefix."""
    prefix_ids = tokenizer.encode(ASSISTANT_PREFIX, add_special_tokens=False)
    lengths: dict[str, list[int]] = {"n_tokens_xy": [], "n_tokens_yx": []}
    for row in pairs.itertuples(index=False):
        for order, column in ((Order.XY, "n_tokens_xy"), (Order.YX, "n_tokens_yx")):
            text = tokenizer.apply_chat_template(
                build_messages(row.prompt, row.response_x, row.response_y, order),
                tokenize=False,
                add_generation_prompt=True,
            )
            input_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            lengths[column].append(len(input_ids) + len(prefix_ids))
    return pairs.assign(**lengths)


def freeze_pairs(
    arena: pd.DataFrame,
    mtbench: pd.DataFrame,
    tokenizer: Any,
    max_tokens: int = 2048,
    ratios: tuple[float, float, float] = (0.7, 0.1, 0.2),
    salt: str = "v1",
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Assemble the deduplicated frozen Arena train/val/test and MT-Bench OOD pair table."""
    arena_count = len(arena)
    arena = exclude_arena_overlaps(arena, mtbench).copy()
    overlap_excluded = arena_count - len(arena)
    arena["source"] = "arena"
    arena["split"] = split_by_prompt(arena, ratios=ratios, salt=salt)
    mtbench = mtbench.copy()
    mtbench["source"] = "mtbench"
    mtbench["split"] = "ood"
    pairs = pd.concat([arena, mtbench], ignore_index=True, sort=False)
    pairs = add_token_lengths(pairs, tokenizer)
    before_length_filter = len(pairs)
    pairs = pairs[
        (pairs["n_tokens_xy"] <= max_tokens) & (pairs["n_tokens_yx"] <= max_tokens)
    ]
    counts = {
        "overlap_excluded": overlap_excluded,
        "after_overlap": len(arena) + len(mtbench),
        "length_excluded": before_length_filter - len(pairs),
        "frozen": len(pairs),
    }
    return (
        pairs[FROZEN_COLUMNS].sort_values(["source", "pair_id"]).reset_index(drop=True),
        counts,
    )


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
