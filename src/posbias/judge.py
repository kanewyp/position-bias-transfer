"""Judges that score presentations: verdict log-probs for A/B/C after the forced "[[" prefix.

HFJudge is the reference implementation (any HF causal LM: Qwen2.5-0.5B on a laptop, 1.5B students,
LoRA adapters via peft). For the 7B teacher at scale, add a vLLM judge with the SAME output columns
(BUILD_GUIDE.md §8) - metrics code does not change.

Output columns added to the presentations frame:
  lp_a, lp_b, lp_c    log-probs of the verdict tokens under the full vocabulary
  greedy_slot         slot of the most likely next token, INVALID if it is not A/B/C   (primary)
  constrained_slot    argmax over A/B/C                                               (sensitivity)
  verdict_mass        P(A) + P(B) + P(C)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from posbias.core import ASSISTANT_PREFIX, VERDICT_TO_SLOT, Slot, build_messages, to_slot

LETTERS = ("A", "B", "C")


def _attach(pres: pd.DataFrame, lps: np.ndarray, greedy: list[str]) -> pd.DataFrame:
    out = pres.copy()
    out["lp_a"], out["lp_b"], out["lp_c"] = lps[:, 0], lps[:, 1], lps[:, 2]
    out["greedy_slot"] = greedy
    out["constrained_slot"] = [str(VERDICT_TO_SLOT[LETTERS[i]]) for i in lps.argmax(axis=1)]
    out["verdict_mass"] = np.exp(lps).sum(axis=1)
    return out


def _verdict_ids(tokenizer: Any) -> list[int]:
    """Resolve A/B/C to single token ids (shared by HFJudge and VLLMJudge)."""
    ids = []
    for letter in LETTERS:
        enc = tokenizer.encode(letter, add_special_tokens=False)
        if len(enc) != 1:
            raise ValueError(f"verdict letter {letter!r} is not a single token: {enc}")
        ids.append(enc[0])
    return ids


def _prompt_ids(
    tok: Any, prefix_ids: list[int], prompt: str, response_x: str, response_y: str, order: str
) -> list[int]:
    """Chat-template text -> ids, then APPEND the prefix ids (never re-tokenize joined text).
    Shared by HFJudge and VLLMJudge (BUILD_GUIDE §8.3: "same routine as HFJudge.prompt_ids")."""
    text = tok.apply_chat_template(
        build_messages(prompt, response_x, response_y, order),
        tokenize=False,
        add_generation_prompt=True,
    )
    return list(tok(text, add_special_tokens=False)["input_ids"]) + prefix_ids


def gather_at_verdict_position(hidden_states: Any, lengths: Any) -> Any:
    """Gather each row's hidden state at its last real (non-pad) token, where the verdict is
    predicted (BUILD_GUIDE §10.2). Shared by HFJudge.score() (then projected through the full
    lm_head, for greedy_slot) and the training forward pass (then projected onto only the
    verdict token ids, never full-vocab, for the loss)."""
    import torch

    idx = torch.arange(hidden_states.size(0), device=hidden_states.device)
    return hidden_states[idx, lengths - 1]


class FakeJudge:
    """Deterministic judges for tests/demos: 'first', 'second', 'oracle' (always right), 'random'."""

    def __init__(self, kind: str = "first", seed: int = 0) -> None:
        if kind not in {"first", "second", "oracle", "random"}:
            raise ValueError(f"unknown fake judge {kind!r}")
        self.kind, self.rng = kind, np.random.default_rng(seed)

    def score(self, pres: pd.DataFrame) -> pd.DataFrame:
        picks = []
        for row in pres.itertuples(index=False):
            if self.kind == "first":
                picks.append(Slot.FIRST)
            elif self.kind == "second":
                picks.append(Slot.SECOND)
            elif self.kind == "oracle":
                picks.append(to_slot(row.human_label, row.order))
            else:
                picks.append([Slot.FIRST, Slot.SECOND][self.rng.integers(2)])
        hi, lo = math.log(0.98), math.log(0.01)
        lps = np.array(
            [[hi if VERDICT_TO_SLOT[L] is p else lo for L in LETTERS] for p in picks], dtype=float
        )
        return _attach(pres, lps, [str(p) for p in picks])


class HFJudge:
    """Scores with a Hugging Face causal LM in one forward pass per batch (no generation)."""

    def __init__(self, model: Any, tokenizer: Any, batch_size: int = 4, max_tokens: int = 2048):
        self.model, self.tok = model.eval(), tokenizer
        self.batch_size, self.max_tokens = batch_size, max_tokens
        self.prefix_ids = tokenizer.encode(ASSISTANT_PREFIX, add_special_tokens=False)
        self.verdict_ids = _verdict_ids(tokenizer)
        self.pad_id = tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = tokenizer.eos_token_id

    @classmethod
    def from_pretrained(cls, model_id: str, device: str | None = None, **kw: Any) -> HFJudge:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        try:
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
        except TypeError:  # older transformers
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        return cls(model.to(device), AutoTokenizer.from_pretrained(model_id), **kw)

    def prompt_ids(self, prompt: str, response_x: str, response_y: str, order: str) -> list[int]:
        """Chat-template text -> ids, then APPEND the prefix ids (never re-tokenize joined text)."""
        return _prompt_ids(self.tok, self.prefix_ids, prompt, response_x, response_y, order)

    def score(self, pres: pd.DataFrame) -> pd.DataFrame:
        import torch

        ids = [
            self.prompt_ids(r.prompt, r.response_x, r.response_y, r.order)
            for r in pres.itertuples(index=False)
        ]
        too_long = [i for i, x in enumerate(ids) if len(x) > self.max_tokens]
        if too_long:
            raise ValueError(f"{len(too_long)} presentations exceed max_tokens; filter pairs first")
        device = next(self.model.parameters()).device
        decoder = self.model.get_decoder()
        head = self.model.get_output_embeddings()
        lps = np.zeros((len(ids), 3))
        greedy = [""] * len(ids)
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        for start in range(0, len(order), self.batch_size):
            batch = order[start : start + self.batch_size]
            lengths = torch.tensor([len(ids[i]) for i in batch])
            x = torch.full((len(batch), int(lengths.max())), self.pad_id, dtype=torch.long)
            mask = torch.zeros_like(x)
            for j, i in enumerate(batch):  # right padding: padded tokens never affect earlier ones
                x[j, : len(ids[i])] = torch.tensor(ids[i])
                mask[j, : len(ids[i])] = 1
            with torch.no_grad():
                h = decoder(
                    input_ids=x.to(device), attention_mask=mask.to(device)
                ).last_hidden_state
                last = gather_at_verdict_position(h, lengths.to(device))
                logp = torch.log_softmax(head(last).float(), dim=-1).cpu()  # (B, vocab)
            for j, i in enumerate(batch):
                lps[i] = logp[j, self.verdict_ids].numpy()
                top = int(logp[j].argmax())
                greedy[i] = (
                    str(VERDICT_TO_SLOT[LETTERS[self.verdict_ids.index(top)]])
                    if top in self.verdict_ids
                    else str(Slot.INVALID)
                )
        return _attach(pres, lps, greedy)


def _parse_generate_logprobs(
    outputs: list[Any], verdict_ids: list[int]
) -> tuple[np.ndarray, list[str]]:
    """Pure parser for vLLM's SamplingParams(max_tokens=1, logprobs=K) outputs (BUILD_GUIDE §8.3).
    Testable without a real engine: outputs[i].outputs[0] needs only .token_ids[0] (the
    greedy-sampled token, exact regardless of K since temperature=0) and .logprobs[0]
    ({token_id: Logprob(logprob=...)}, always including the sampled token plus the top K).
    NaN in the returned lps marks a verdict letter missing from the top K: resolve with the
    exact fallback (score() does this), never report it as-is.
    """
    n = len(outputs)
    lps = np.full((n, 3), np.nan)
    greedy = [str(Slot.INVALID)] * n
    for i, out in enumerate(outputs):
        completion = out.outputs[0]
        top_id = completion.token_ids[0]
        logprob_map = completion.logprobs[0]
        if top_id in verdict_ids:
            greedy[i] = str(VERDICT_TO_SLOT[LETTERS[verdict_ids.index(top_id)]])
        for k, vid in enumerate(verdict_ids):
            if vid in logprob_map:
                lps[i, k] = logprob_map[vid].logprob
    return lps, greedy


class VLLMJudge:
    """Scores with vLLM (BUILD_GUIDE §8.3): the teacher's serving path, and the path every
    FINAL reported number uses (§8.5 - HFJudge is for development/cross-check only).
    Same output contract as HFJudge/FakeJudge, plus `scoring_method` ("topk" or "exact"):
    report its mean (== 1 - fallback rate) alongside the metrics.
    """

    def __init__(
        self, llm: Any, tokenizer: Any, max_tokens: int = 2048, lora_request: Any | None = None
    ) -> None:
        self.llm, self.tok = llm, tokenizer
        self.max_tokens, self.lora_request = max_tokens, lora_request
        self.prefix_ids = tokenizer.encode(ASSISTANT_PREFIX, add_special_tokens=False)
        self.verdict_ids = _verdict_ids(tokenizer)

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        max_model_len: int,
        lora_path: str | None = None,
        tokenizer_id: str | None = None,
        **engine_kwargs: Any,
    ) -> VLLMJudge:
        """BUILD_GUIDE §8.3 engine defaults; pass overrides (e.g. gpu_memory_utilization) via kwargs."""
        from transformers import AutoTokenizer
        from vllm import LLM
        from vllm.lora.request import LoRARequest

        engine_kwargs.setdefault("dtype", "bfloat16")
        engine_kwargs.setdefault("gpu_memory_utilization", 0.9)
        engine_kwargs.setdefault("enable_prefix_caching", True)
        engine_kwargs.setdefault("max_logprobs", 20)
        if lora_path is not None:
            engine_kwargs.setdefault("enable_lora", True)
            engine_kwargs.setdefault("max_lora_rank", 16)
        llm = LLM(model=model_id, max_model_len=max_model_len, **engine_kwargs)
        tok = AutoTokenizer.from_pretrained(tokenizer_id or model_id)
        lora_request = (
            LoRARequest(lora_name="adapter", lora_int_id=1, lora_path=lora_path)
            if lora_path
            else None
        )
        return cls(llm, tok, max_tokens=max_model_len - 16, lora_request=lora_request)

    def prompt_ids(self, prompt: str, response_x: str, response_y: str, order: str) -> list[int]:
        return _prompt_ids(self.tok, self.prefix_ids, prompt, response_x, response_y, order)

    def score(self, pres: pd.DataFrame) -> pd.DataFrame:
        from vllm import SamplingParams

        ids = [
            self.prompt_ids(r.prompt, r.response_x, r.response_y, r.order)
            for r in pres.itertuples(index=False)
        ]
        too_long = [i for i, x in enumerate(ids) if len(x) > self.max_tokens]
        if too_long:
            raise ValueError(f"{len(too_long)} presentations exceed max_tokens; filter pairs first")

        outputs = self.llm.generate(
            prompts=ids,
            sampling_params=SamplingParams(max_tokens=1, temperature=0, logprobs=20),
            lora_request=self.lora_request,
            use_tqdm=False,
        )
        lps, greedy = _parse_generate_logprobs(outputs, self.verdict_ids)
        method = np.full(len(ids), "topk", dtype=object)

        # Exact fallback (BUILD_GUIDE §8.3): any verdict letter missing from the top-20 AND not
        # the sampled token. Prefix caching makes this cheap - only the appended token is new.
        missing = [(i, k) for i in range(len(ids)) for k in range(3) if np.isnan(lps[i, k])]
        if missing:
            exact_prompts = [ids[i] + [self.verdict_ids[k]] for i, k in missing]
            exact_out = self.llm.generate(
                prompts=exact_prompts,
                sampling_params=SamplingParams(max_tokens=1, temperature=0, prompt_logprobs=1),
                lora_request=self.lora_request,
                use_tqdm=False,
            )
            for (i, k), out in zip(missing, exact_out, strict=True):
                lps[i, k] = out.prompt_logprobs[-1][self.verdict_ids[k]].logprob
                method[i] = "exact"

        out = _attach(pres, lps, greedy)
        out["scoring_method"] = method
        return out
