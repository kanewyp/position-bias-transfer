"""Trainer (BUILD_GUIDE §10). Pure helpers run everywhere; loss, OOM retry and the end-to-end /
resume checks need the `ml` extra (torch, transformers, peft) and are skipped without it."""

import json

import numpy as np
import pytest

from posbias.train import (
    build_micro_batch_schedule,
    lr_lambda,
    make_epoch_micro_batches,
    run_metadata,
)

# ---- pure helpers ---------------------------------------------------------------------------


def test_lr_lambda_warmup_then_cosine_to_floor():
    assert lr_lambda(0, 10, 100) == 0.0
    assert lr_lambda(5, 10, 100) == pytest.approx(0.5)
    assert lr_lambda(10, 10, 100) == pytest.approx(1.0)
    assert lr_lambda(100, 10, 100) == pytest.approx(0.1)
    assert lr_lambda(500, 10, 100) == pytest.approx(0.1)
    values = [lr_lambda(s, 10, 100) for s in range(10, 101)]
    assert all(a >= b for a, b in zip(values, values[1:], strict=False))


def test_epoch_covers_every_row_once_and_sorts_within_chunks():
    rng = np.random.default_rng(0)
    lengths = rng.integers(10, 500, size=1000)
    mbs = make_epoch_micro_batches(1000, np.random.default_rng(1), 4, lengths)
    rows = np.concatenate(mbs)
    assert sorted(rows) == list(range(1000))
    assert all(len(mb) <= 4 for mb in mbs)
    assert all((np.diff(lengths[mb]) >= 0).all() for mb in mbs)


def test_schedule_consumes_s_times_e_examples_reproducibly():
    lengths = np.arange(50)
    a = build_micro_batch_schedule(50, lengths, seed=3, s_steps=20, e_batch=8, micro_batch=4)
    b = build_micro_batch_schedule(50, lengths, seed=3, s_steps=20, e_batch=8, micro_batch=4)
    c = build_micro_batch_schedule(50, lengths, seed=4, s_steps=20, e_batch=8, micro_batch=4)
    assert sum(len(mb) for mb in a) >= 20 * 8
    assert len(a) >= 20 * (8 // 4)  # enough micro-batches for every optimizer step
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    assert not all(np.array_equal(x, y) for x, y in zip(a, c, strict=False))


def test_run_metadata_has_versions_and_sha_keys():
    meta = run_metadata()
    assert set(meta) == {"versions", "git_sha"}


# ---- torch-dependent ------------------------------------------------------------------------


def test_verdict_loss_is_cross_entropy_for_hard_labels_and_kl_for_soft():
    torch = pytest.importorskip("torch")
    from posbias.train import verdict_loss

    torch.manual_seed(0)
    z = torch.randn(5, 3)
    labels = torch.tensor([0, 1, 2, 0, 1])
    hard = torch.nn.functional.one_hot(labels, 3).float()
    ce = torch.nn.functional.cross_entropy(z, labels)
    assert torch.allclose(verdict_loss(z, hard, tau=1.0), ce, atol=1e-6)

    p = torch.softmax(torch.randn(5, 3), dim=-1)
    tau = 2.0
    kl = (p * (p.log() - torch.log_softmax(z / tau, -1))).sum(-1).mean() * tau**2
    assert torch.allclose(verdict_loss(z, p, tau=tau), kl, atol=1e-6)
    assert verdict_loss(z, torch.softmax(z / tau, -1), tau=tau).abs() < 1e-6


def test_oom_retry_gives_the_same_gradient_as_one_batch():
    torch = pytest.importorskip("torch")
    from posbias.train import backward_with_oom_retry

    torch.manual_seed(0)
    x, y = torch.randn(8, 4), torch.randn(8)
    w = torch.zeros(4, requires_grad=True)

    def loss_on(idx):
        return ((x[idx] @ w - y[idx]) ** 2).mean()

    def flaky(idx):  # pretend anything larger than 3 examples runs out of memory
        if len(idx) > 3:
            raise torch.cuda.OutOfMemoryError("simulated")
        return loss_on(idx)

    idx = np.arange(8)
    loss_on(idx).backward()
    want = w.grad.clone()
    w.grad = None
    # two micro-batches of 4 in one step, each split by the retry
    for mb in (idx[:4], idx[4:]):
        backward_with_oom_retry(flaky, mb, divisor=8)
    assert torch.allclose(w.grad, want, atol=1e-6)


def _tiny_setup():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("tokenizers")
    pytest.importorskip("peft")
    from test_hf_judge import _tiny

    from posbias.conditions import build_gold_table
    from posbias.data import toy_pairs

    pairs = toy_pairs()
    return _tiny, build_gold_table(pairs, len(pairs))


def _adapter_tensors(run_dir):
    from safetensors.torch import load_file

    return load_file(str(run_dir / "adapter" / "adapter_model.safetensors"))


def test_train_writes_the_run_folder_contract(tmp_path):
    tiny, table = _tiny_setup()
    from posbias.train import train

    model, tok = tiny()
    adapter = train(
        table, tmp_path, seed=0, steps=3, effective_batch=4, micro_batch=2,
        model=model, tokenizer=tok, extra_config={"condition": "gold"},
    )
    assert adapter == tmp_path / "adapter" and adapter.exists()
    assert (tmp_path / "train_table.parquet").exists()
    log = [json.loads(line) for line in (tmp_path / "train_log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in log] == [1, 2, 3]
    assert all(np.isfinite(r["loss"]) for r in log)
    config = json.loads((tmp_path / "train_config.json").read_text())
    assert config["condition"] == "gold" and config["steps"] == 3
    assert config["label_B_pos"] == 0.0 and config["label_A"] == 1.0
    assert "versions" in config and "git_sha" in config


def test_resumed_run_equals_uninterrupted_run(tmp_path):
    tiny, table = _tiny_setup()
    from posbias.train import train

    kw = {"seed": 0, "steps": 4, "effective_batch": 4, "micro_batch": 2}
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    model, tok = tiny()
    train(table, full, model=model, tokenizer=tok, **kw)

    model, tok = tiny()
    assert train(table, resumed, model=model, tokenizer=tok, stop_at_step=2, **kw) is None
    model, tok = tiny()  # a fresh process: new model, state comes only from the checkpoint
    train(table, resumed, model=model, tokenizer=tok, **kw)

    a, b = _adapter_tensors(full), _adapter_tensors(resumed)
    assert a.keys() == b.keys()
    assert any(t.abs().sum() > 0 for name, t in a.items() if "lora_B" in name)  # it trained
    for name in a:
        assert np.allclose(a[name].float().numpy(), b[name].float().numpy(), atol=1e-6), name
