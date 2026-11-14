import numpy as np
import pandas as pd

from posbias.data import (
    FROZEN_COLUMNS,
    add_ids,
    exclude_arena_overlaps,
    freeze_pairs,
    load_mtbench,
    parse_turns,
    prepare_arena,
    prepare_mtbench,
    split_by_prompt,
    to_presentations,
    toy_pairs,
)


def test_parse_turns_handles_all_arena_encodings():
    assert parse_turns(["a"]) == ["a"]
    assert parse_turns(np.array(["a", "b"], dtype=object)) == ["a", "b"]
    assert parse_turns('["a", null]') == ["a", None]
    assert parse_turns("not json") is None
    assert parse_turns(None) is None


def test_pair_id_ignores_response_order():
    a = add_ids(toy_pairs().iloc[[0]])
    swapped = a.rename(columns={"response_x": "response_y", "response_y": "response_x"})
    assert add_ids(swapped)["pair_id"].item() == a["pair_id"].item()


def test_split_keeps_prompts_together():
    pairs = toy_pairs()
    pairs = add_ids(pairs.assign(prompt=["same prompt"] * 3 + list(pairs["prompt"][3:])))
    split = split_by_prompt(pairs)
    assert split.groupby(pairs["prompt_id"]).nunique().max() == 1


def test_every_pair_gets_both_orders():
    pres = to_presentations(toy_pairs())
    assert len(pres) == 12
    assert (pres.groupby("pair_id")["order"].apply(sorted).str.join(",") == "XY,YX").all()


def _conversation(prompt, response):
    return [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}]


def test_prepare_arena_reports_funnel_and_keeps_decisive_single_turn_pairs():
    raw = pd.DataFrame(
        [
            {
                "prompt": ["p"],
                "response_a": ["a"],
                "response_b": ["b"],
                "winner_tie": 0,
                "winner_model_a": 1,
                "winner_model_b": 0,
            },
            {
                "prompt": ["p"],
                "response_a": ["b"],
                "response_b": ["a"],
                "winner_tie": 0,
                "winner_model_a": 0,
                "winner_model_b": 1,
            },
            {
                "prompt": ["p2", "follow-up"],
                "response_a": ["a", "a2"],
                "response_b": ["b", "b2"],
                "winner_tie": 0,
                "winner_model_a": 1,
                "winner_model_b": 0,
            },
            {
                "prompt": ["p3"],
                "response_a": ["same"],
                "response_b": ["same"],
                "winner_tie": 0,
                "winner_model_a": 1,
                "winner_model_b": 0,
            },
        ]
    )
    pairs, funnel = prepare_arena(raw)
    assert len(pairs) == 1
    pair = pairs.iloc[0]
    assert pair["response_x"] == "a"
    assert pair["human_label"] == "X"
    assert funnel == {
        "raw_rows": 4,
        "single_turn": 3,
        "complete": 3,
        "distinct": 2,
        "decisive": 2,
        "conflicting_duplicate_groups": 0,
        "deduplicated": 1,
    }


def test_prepare_arena_drops_duplicate_pairs_with_conflicting_aligned_labels():
    raw = pd.DataFrame(
        [
            {
                "prompt": ["p"],
                "response_a": ["a"],
                "response_b": ["b"],
                "winner_tie": 0,
                "winner_model_a": winner_a,
                "winner_model_b": 1 - winner_a,
            }
            for winner_a in (1, 0)
        ]
    )
    pairs, funnel = prepare_arena(raw)
    assert pairs.empty
    assert funnel["conflicting_duplicate_groups"] == 1
    assert funnel["deduplicated"] == 0


def test_mtbench_majority_vote_tie_and_alphabetical_content_order():
    raw = pd.DataFrame(
        [
            {
                "question_id": 1,
                "model_a": "zeta",
                "model_b": "alpha",
                "winner": winner,
                "turn": 1,
                "conversation_a": _conversation("question one", "from zeta"),
                "conversation_b": _conversation("question one", "from alpha"),
            }
            for winner in ("model_a", "model_a", "model_b")
        ]
        + [
            {
                "question_id": 2,
                "model_a": "alpha",
                "model_b": "beta",
                "winner": winner,
                "turn": 1,
                "conversation_a": _conversation("question two", "from alpha"),
                "conversation_b": _conversation("question two", "from beta"),
            }
            for winner in ("model_a", "model_b")
        ]
        + [
            {
                "question_id": 3,
                "model_a": "alpha",
                "model_b": "beta",
                "winner": "model_a",
                "turn": 2,
                "conversation_a": _conversation("turn two", "a"),
                "conversation_b": _conversation("turn two", "b"),
            }
        ]
    )
    pairs, funnel = prepare_mtbench(raw)
    majority = pairs[pairs["prompt_id"] == "mtb-q1"].iloc[0]
    tied = pairs[pairs["prompt_id"] == "mtb-q2"].iloc[0]
    assert majority["response_x"] == "from alpha"
    assert majority["human_label"] == "Y"
    assert majority["n_votes"] == 3
    assert tied["human_label"] == "TIE"
    assert tied["n_votes"] == 2
    assert funnel["turn_1"] == 5
    assert funnel["aggregated_pairs"] == 2
    assert funnel["majority_decisive"] == 1
    assert funnel["tie_or_no_majority"] == 1


def test_mtbench_pair_ids_distinguish_model_pairs_with_same_response_text():
    rows = []
    for model_a, model_b in (("alpha", "beta"), ("gamma", "zeta")):
        for winner in ("model_a", "model_a", "model_b"):
            rows.append(
                {
                    "question_id": 4,
                    "model_a": model_a,
                    "model_b": model_b,
                    "winner": winner,
                    "turn": 1,
                    "conversation_a": _conversation("shared question", "response a"),
                    "conversation_b": _conversation("shared question", "response b"),
                }
            )
    pairs, _ = prepare_mtbench(pd.DataFrame(rows))
    assert len(pairs) == 2
    assert pairs["pair_id"].nunique() == 2


def test_load_mtbench_uses_human_split(monkeypatch):
    raw = pd.DataFrame(
        [
            {
                "question_id": 1,
                "model_a": "alpha",
                "model_b": "beta",
                "winner": "model_a",
                "turn": 1,
                "conversation_a": _conversation("question", "answer a"),
                "conversation_b": _conversation("question", "answer b"),
            }
        ]
    )

    class _Dataset:
        @staticmethod
        def to_pandas():
            return raw

    def fake_load_dataset(dataset_id, split):
        assert dataset_id == "lmsys/mt_bench_human_judgments"
        assert split == "human"
        return _Dataset()

    monkeypatch.setattr("datasets.load_dataset", fake_load_dataset)
    assert load_mtbench()["prompt_id"].tolist() == ["mtb-q1"]


def test_exclude_arena_overlaps_uses_exact_and_fuzzy_prompt_matching():
    mtbench = pd.DataFrame({"prompt": ["What is the capital of France"]})
    arena = pd.DataFrame(
        {
            "prompt": [
                "what is the capital of france",
                "What is the capital of France!",
                "How does photosynthesis work?",
            ]
        }
    )
    kept = exclude_arena_overlaps(arena, mtbench)
    assert kept["prompt"].tolist() == ["How does photosynthesis work?"]


class _LengthTokenizer:
    @staticmethod
    def encode(text, add_special_tokens=False):
        return [0, 1]

    @staticmethod
    def apply_chat_template(messages, tokenize=False, add_generation_prompt=True):
        return "\n".join(message["content"] for message in messages)

    @staticmethod
    def __call__(text, add_special_tokens=False):
        return {"input_ids": list(range(len(text)))}


def test_freeze_pairs_adds_both_order_lengths_and_splits():
    arena = add_ids(toy_pairs().iloc[[0]].copy())
    mtbench, _ = prepare_mtbench(
        pd.DataFrame(
            [
                {
                    "question_id": 9,
                    "model_a": "a",
                    "model_b": "b",
                    "winner": "model_a",
                    "turn": 1,
                    "conversation_a": _conversation("OOD question", "answer a"),
                    "conversation_b": _conversation("OOD question", "answer b"),
                }
            ]
        )
    )
    pairs, funnel = freeze_pairs(arena, mtbench, _LengthTokenizer(), max_tokens=5000)
    assert list(pairs.columns) == FROZEN_COLUMNS
    assert set(pairs["source"]) == {"arena", "mtbench"}
    assert pairs.loc[pairs["source"] == "mtbench", "split"].item() == "ood"
    assert (pairs["n_tokens_xy"] > 0).all()
    assert (pairs["n_tokens_yx"] > 0).all()
    assert pairs.loc[pairs["source"] == "mtbench", "n_votes"].item() == 1
    assert funnel == {
        "overlap_excluded": 0,
        "after_overlap": 2,
        "length_excluded": 0,
        "frozen": 2,
    }
    too_short_limit, length_funnel = freeze_pairs(
        arena, mtbench, _LengthTokenizer(), max_tokens=10
    )
    assert too_short_limit.empty
    assert length_funnel["length_excluded"] == 2
