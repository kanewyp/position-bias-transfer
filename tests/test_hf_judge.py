"""HFJudge mechanics on a tiny random Qwen2 + a locally built tokenizer (no downloads).
Skipped unless the `ml` extra is installed. Checks the verdict-position gather against a plain
full forward, with right padding and mixed lengths."""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from posbias.data import to_presentations, toy_pairs  # noqa: E402
from posbias.judge import HFJudge, gather_at_verdict_position  # noqa: E402

CHAT = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
    "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def _tiny():
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers

    chars = [chr(c) for c in range(32, 127)] + ["\n"]
    vocab = {"<unk>": 0, "<pad>": 1, "<|im_start|>": 2, "<|im_end|>": 3}
    vocab.update({c: i + 4 for i, c in enumerate(chars)})
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Split(Regex("."), behavior="isolated")
    tok = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tk,
        unk_token="<unk>",
        pad_token="<pad>",
        additional_special_tokens=["<|im_start|>", "<|im_end|>"],
    )
    tok.chat_template = CHAT
    cfg = transformers.Qwen2Config(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=4096,
    )
    torch.manual_seed(0)
    return transformers.Qwen2ForCausalLM(cfg), tok


def test_gather_matches_full_forward():
    model, tok = _tiny()
    judge = HFJudge(model, tok, batch_size=3, max_tokens=4096)
    pres = to_presentations(toy_pairs())
    out = judge.score(pres)
    for r in out.itertuples(index=False):
        ids = torch.tensor([judge.prompt_ids(r.prompt, r.response_x, r.response_y, r.order)])
        with torch.no_grad():
            logp = torch.log_softmax(model(ids).logits[0, -1].float(), -1)
        want = logp[judge.verdict_ids].numpy()
        assert abs(r.lp_a - want[0]) < 1e-4 and abs(r.lp_c - want[2]) < 1e-4
    assert set(out["greedy_slot"]) <= {"FIRST", "SECOND", "TIE", "INVALID"}
    assert out["verdict_mass"].between(0, 1).all()


def test_prompt_ends_with_prefix():
    model, tok = _tiny()
    judge = HFJudge(model, tok)
    ids = judge.prompt_ids("Q?", "x", "y", "XY")
    assert ids[-len(judge.prefix_ids) :] == judge.prefix_ids


def test_gather_at_verdict_position_picks_last_real_token():
    # 3 rows, right-padded to width 5; lengths are the real (non-pad) token counts.
    hidden = torch.arange(3 * 5 * 2, dtype=torch.float32).reshape(3, 5, 2)
    lengths = torch.tensor([5, 2, 4])  # row 0 uses all 5 positions; row 1 only 2; row 2 only 4
    picked = gather_at_verdict_position(hidden, lengths)
    for row, length in enumerate(lengths.tolist()):
        assert torch.equal(picked[row], hidden[row, length - 1])