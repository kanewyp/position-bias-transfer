import numpy as np

from posbias.data import add_ids, parse_turns, split_by_prompt, to_presentations, toy_pairs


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
