"""Smoke test before the real pilot items: confirm VLLMJudge works end to end against a real
vLLM engine, using the tiny demo model (Qwen2.5-0.5B, never for results, BUILD_GUIDE §5).
Cross-checks against HFJudge on the same presentations.
"""

from __future__ import annotations

from posbias.data import to_presentations, toy_pairs
from posbias.judge import HFJudge, VLLMJudge

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def main() -> None:
    pres = to_presentations(toy_pairs())

    hf = HFJudge.from_pretrained(MODEL)
    hf_out = hf.score(pres)

    vllm_judge = VLLMJudge.from_pretrained(MODEL, max_model_len=2048 + 16)
    vllm_out = vllm_judge.score(pres)

    agree = (hf_out["constrained_slot"].values == vllm_out["constrained_slot"].values).mean()
    print(f"HF vs vLLM constrained-slot agreement on {len(pres)} toy presentations: {agree:.3f}")
    print("scoring_method counts:\n", vllm_out["scoring_method"].value_counts())
    assert agree >= 0.99, "VLLMJudge disagrees with HFJudge on toy pairs -- debug before scaling up"
    print("OK: VLLMJudge matches HFJudge on the smoke test.")


if __name__ == "__main__":
    main()