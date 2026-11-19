"""VLLMJudge logic without a real engine or GPU (BUILD_GUIDE §8.3). Exercises the pure parser
unconditionally, and the full score() fallback path with a scripted stand-in for vllm.LLM.
The real engine path (from_pretrained, a real vllm.LLM) can only be exercised on a GPU VM with
the `vllm` extra installed; that test is skipped here via pytest.importorskip.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from posbias.data import to_presentations, toy_pairs
from posbias.judge import VLLMJudge, _parse_generate_logprobs

# Arbitrary token ids standing in for a tokenizer's A/B/C ids in these scripted tests.
A_ID, B_ID, C_ID, OTHER_ID = 10, 11, 12, 99
VERDICT_IDS = [A_ID, B_ID, C_ID]


@dataclass
class _Logprob:
    logprob: float


@dataclass
class _Completion:
    token_ids: list
    logprobs: list


@dataclass
class _Output:
    outputs: list
    prompt_logprobs: list | None = None


def _topk_output(top_id: int, logprobs: dict[int, float]) -> _Output:
    return _Output(outputs=[_Completion([top_id], [{k: _Logprob(v) for k, v in logprobs.items()}])])


def test_parse_generate_logprobs_all_present():
    out = _topk_output(A_ID, {A_ID: -0.1, B_ID: -2.0, C_ID: -5.0})
    lps, greedy = _parse_generate_logprobs([out], VERDICT_IDS)
    assert greedy == ["FIRST"]
    assert not np.isnan(lps).any()
    assert lps[0].tolist() == [-0.1, -2.0, -5.0]


def test_parse_generate_logprobs_missing_marks_nan_and_greedy_invalid():
    out = _topk_output(OTHER_ID, {OTHER_ID: -0.01, A_ID: -3.0})  # B, C fell out of the top-K
    lps, greedy = _parse_generate_logprobs([out], VERDICT_IDS)
    assert greedy == ["INVALID"]  # the true greedy token isn't A/B/C
    assert not np.isnan(lps[0, 0])  # A was present
    assert np.isnan(lps[0, 1]) and np.isnan(lps[0, 2])  # B, C need the exact fallback


class _FakeLLM:
    """Stand-in for vllm.LLM: routes by whether prompt_logprobs is requested, like the real
    engine distinguishes a plain generation call from an echo/scoring call."""

    def __init__(self, topk_outputs: list[_Output], exact_logprob: float):
        self.topk_outputs, self.exact_logprob = topk_outputs, exact_logprob
        self.calls: list[tuple[list, object]] = []

    def generate(self, prompt_token_ids, sampling_params, lora_request=None, use_tqdm=True):
        self.calls.append((prompt_token_ids, sampling_params))
        if sampling_params.prompt_logprobs is not None:
            return [
                _Output(
                    outputs=[_Completion([0], [{}])],
                    prompt_logprobs=[None, {ids[-1]: _Logprob(self.exact_logprob)}],
                )
                for ids in prompt_token_ids
            ]
        return self.topk_outputs


class _TinyTok:
    """Encodes 'A'/'B'/'C'/'[[' to fixed ids; content doesn't matter for this test."""

    def encode(self, text, add_special_tokens=False):
        fixed = {"A": A_ID, "B": B_ID, "C": C_ID, "[[": 1}
        return [fixed[text]] if text in fixed else [len(text)]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "|".join(m["content"] for m in messages)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [2]}


def test_score_uses_exact_fallback_for_missing_letters():
    pytest.importorskip("vllm")  # only this test builds a real SamplingParams
    pres = to_presentations(toy_pairs()).head(1)
    topk_outputs = [_topk_output(OTHER_ID, {OTHER_ID: -0.01, A_ID: -3.0})]
    llm = _FakeLLM(topk_outputs, exact_logprob=-7.5)
    judge = VLLMJudge(llm, _TinyTok(), max_tokens=4096)

    out = judge.score(pres)

    assert len(llm.calls) == 2  # one topk pass, one exact-fallback pass
    assert out.loc[0, "scoring_method"] == "exact"
    assert out.loc[0, "greedy_slot"] == "INVALID"
    assert out.loc[0, "lp_b"] == -7.5
    assert out.loc[0, "lp_c"] == -7.5
