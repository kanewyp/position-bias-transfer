"""Verdict-only LoRA trainer (BUILD_GUIDE §10), shared by every trained condition.

Copied from experiments/kw-e1/03_train.py (left unchanged) so that E2 and later slices can import
it (§4.2). An uninterrupted run follows the same recipe, including 03_train.py's gradient
scaling (GRAD_SCALING below). Differences from that script:
  - resume restores the LoRA weights (03_train.py restored only optimizer/scheduler/RNG);
  - checkpoints are written only at optimizer-step boundaries, atomically, with the CUDA RNG;
  - the logged loss is the step's mean; train_config.json records package versions + git SHA;
  - gradient checkpointing uses use_reentrant=False (docs/VM_RUNBOOK.md).

torch / transformers / peft are imported lazily so the pure helpers are usable without `ml`.
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import time
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from posbias import core
from posbias.conditions import label_metrics
from posbias.judge import _prompt_ids, _verdict_ids, gather_at_verdict_position

STUDENT = "Qwen/Qwen2.5-1.5B-Instruct"
N_PAIRS = 8_000  # D4
S_STEPS = 500  # D4
E_BATCH = 32  # D4
LR = 1e-4  # D11
MICRO_BATCH = 4  # keep equal to E1's: with GRAD_SCALING "e1" the gradient scales with it
# How micro-batch gradients are weighted within an optimizer step:
#   "e1"   - len(mb) / accumulation_steps, as in experiments/kw-e1/03_train.py. The summed
#            gradient is micro_batch x the batch-mean gradient, so grad clipping (1.0) and the
#            result depend on micro_batch. Kept for now so E2 matches E1 Gold (E2's q = 0).
#   "mean" - len(mb) / examples in the step: the true batch mean (pre-OOM-retry E1 version).
# Pending confirmation of which one produced the E1 runs.
GRAD_SCALING = "e1"
WARMUP_FRAC = 0.03
MIN_LR_FRAC = 0.10
CHECKPOINT_EVERY_SECONDS = 30 * 60
MAX_TOKENS = 2048 + 16
LORA = {
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}


def set_all_seeds(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def add_lora(model: Any, seed: int) -> Any:
    """Gradient checkpointing + LoRA (BUILD_GUIDE §10.1); the seed is set BEFORE wrapping."""
    from peft import LoraConfig, TaskType, get_peft_model

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    set_all_seeds(seed)
    return get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, **LORA))


def build_model(seed: int, model_id: str = STUDENT) -> tuple[Any, Any]:
    """Load the student in bf16 with sdpa attention and wrap it with LoRA."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    kw = {"attn_implementation": "sdpa"}
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, **kw)
    except TypeError:  # older transformers
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, **kw)
    model = add_lora(model, seed)
    return model.to("cuda" if torch.cuda.is_available() else "cpu"), tok


def verdict_loss(logits: Any, target_probs: Any, tau: float) -> Any:
    """BUILD_GUIDE §10.3: tau^2 * sum_k p_k (log p_k - log_softmax(z / tau)_k), batch mean.
    One-hot targets with tau = 1 reduce to cross-entropy."""
    import torch

    logp_model = torch.log_softmax(logits.float() / tau, dim=-1)
    entropy_term = torch.special.xlogy(target_probs, target_probs).sum(dim=-1)
    cross_term = (target_probs * logp_model).sum(dim=-1)
    return (tau**2 * (entropy_term - cross_term)).mean()


def lr_lambda(step: int, warmup_steps: int, total_steps: int, min_ratio: float = MIN_LR_FRAC) -> float:
    """Linear warmup, then cosine decay to min_ratio of the peak lr (BUILD_GUIDE §10.4)."""
    if step < warmup_steps:
        return step / max(1, warmup_steps)
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


def make_epoch_micro_batches(
    n_rows: int, rng: np.random.Generator, micro_batch: int, lengths: np.ndarray
) -> list[np.ndarray]:
    """BUILD_GUIDE §10.5: permute, chunk into groups of 64 * micro_batch, sort each chunk by
    length, split into micro-batches, then shuffle the micro-batch order."""
    group_size = 64 * micro_batch
    order = rng.permutation(n_rows)
    micro_batches = []
    for start in range(0, n_rows, group_size):
        chunk = order[start : start + group_size]
        chunk = chunk[np.argsort(lengths[chunk])]  # default kind, as in E1: same batches
        micro_batches.extend(
            chunk[i : i + micro_batch] for i in range(0, len(chunk), micro_batch)
        )
    rng.shuffle(micro_batches)
    return micro_batches


def build_micro_batch_schedule(
    n_rows: int, lengths: np.ndarray, seed: int, s_steps: int, e_batch: int, micro_batch: int
) -> list[np.ndarray]:
    """Concatenate epochs until s_steps * e_batch examples are scheduled (BUILD_GUIDE §10.5), with
    one rng across epochs so every epoch is shuffled differently but reproducibly."""
    rng = np.random.default_rng(seed)
    target = s_steps * e_batch
    schedule: list[np.ndarray] = []
    consumed = 0
    while consumed < target:
        for mb in make_epoch_micro_batches(n_rows, rng, micro_batch, lengths):
            schedule.append(mb)
            consumed += len(mb)
            if consumed >= target:
                break
    return schedule


def batch_to_tensors(
    targets: np.ndarray, idx: np.ndarray, prompt_ids: list[list[int]], pad_id: int, device: Any
) -> tuple[Any, Any, Any, Any]:
    """Right-padded input ids, attention mask, lengths and (B, 3) targets for rows idx."""
    import torch

    lengths = [len(prompt_ids[i]) for i in idx]
    x = torch.full((len(idx), max(lengths)), pad_id, dtype=torch.long)
    mask = torch.zeros_like(x)
    for j, i in enumerate(idx):
        x[j, : lengths[j]] = torch.tensor(prompt_ids[i])
        mask[j, : lengths[j]] = 1
    t = torch.tensor(targets[idx], dtype=torch.float32)
    return x.to(device), mask.to(device), torch.tensor(lengths, device=device), t.to(device)


def backward_with_oom_retry(
    forward_fn: Callable[[np.ndarray], Any], idx: np.ndarray, divisor: float
) -> float:
    """Backward forward_fn(idx) (a mean loss over idx) with weight len(idx) / divisor. On CUDA
    OOM, split idx in half and retry each half with its own weight: the summed gradient is
    unchanged and no example is skipped (BUILD_GUIDE §10.4 matched budget). Returns the mean
    loss over idx."""
    import torch

    try:
        loss = forward_fn(idx)
        (loss * (len(idx) / divisor)).backward()
        return float(loss.item())
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(idx) <= 1:
            raise RuntimeError(
                "OOM on a single example: this sequence does not fit on the GPU at any batch "
                "size. Use a VM with more memory (g2-standard-8)."
            ) from None
        mid = len(idx) // 2
        left = backward_with_oom_retry(forward_fn, idx[:mid], divisor)
        right = backward_with_oom_retry(forward_fn, idx[mid:], divisor)
        return (left * mid + right * (len(idx) - mid)) / len(idx)


def save_checkpoint(
    path: Path, model: Any, optimizer: Any, scheduler: Any, step: int, schedule_pos: int
) -> None:
    """Resume state at an optimizer-step boundary (BUILD_GUIDE §10.6), written atomically."""
    import torch

    path.mkdir(parents=True, exist_ok=True)
    state = {
        "trainable": {
            n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad
        },
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": step,
        "schedule_pos": schedule_pos,
        "rng_python": random.getstate(),
        "rng_numpy": np.random.get_state(),
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    tmp = path / "resume_state.pt.tmp"
    torch.save(state, tmp)
    os.replace(tmp, path / "resume_state.pt")


def load_checkpoint(path: Path, model: Any, optimizer: Any, scheduler: Any) -> tuple[int, int]:
    """Restore LoRA weights, optimizer, scheduler and RNG; returns (step, schedule_pos)."""
    import torch

    state = torch.load(path / "resume_state.pt", map_location="cpu", weights_only=False)
    params = dict(model.named_parameters())
    missing = [n for n, p in params.items() if p.requires_grad and n not in state["trainable"]]
    if missing:
        raise ValueError(f"checkpoint lacks {len(missing)} trainable tensors, e.g. {missing[0]}")
    with torch.no_grad():
        for name, value in state["trainable"].items():
            params[name].copy_(value)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    random.setstate(state["rng_python"])
    np.random.set_state(state["rng_numpy"])
    torch.set_rng_state(state["rng_torch"])
    if state["rng_cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["rng_cuda"])
    return state["step"], state["schedule_pos"]


def run_metadata() -> dict[str, Any]:
    """Package versions and git SHA for config files (BUILD_GUIDE §0.5, §4.3)."""
    versions = {}
    for pkg in ("torch", "transformers", "peft", "vllm"):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        sha = None
    return {"versions": versions, "git_sha": sha}


def train(
    table: pd.DataFrame,
    run_dir: str | Path,
    seed: int,
    *,
    steps: int = S_STEPS,
    effective_batch: int = E_BATCH,
    micro_batch: int = MICRO_BATCH,
    lr: float = LR,
    model: Any = None,
    tokenizer: Any = None,
    extra_config: dict[str, Any] | None = None,
    max_tokens: int = MAX_TOKENS,
    checkpoint_every_seconds: float = CHECKPOINT_EVERY_SECONDS,
    stop_at_step: int | None = None,
) -> Path | None:
    """Train LoRA on a §9.1 training table and write the §4.3 training files into run_dir.

    model/tokenizer: a base (un-adapted) causal LM and its tokenizer; default loads STUDENT.
    Resumes automatically from run_dir/resume/. stop_at_step simulates a preemption (tests):
    the run checkpoints after that step and returns None. Returns the adapter directory.
    """
    import torch

    if effective_batch % micro_batch:
        raise ValueError("effective_batch must be a multiple of micro_batch")
    if GRAD_SCALING not in ("e1", "mean"):
        raise ValueError(f"unknown GRAD_SCALING {GRAD_SCALING!r}")
    run_dir = Path(run_dir)
    resume_dir = run_dir / "resume"
    t_start = time.time()

    table = table.reset_index(drop=True)
    taus = table["tau"].unique()
    if len(taus) != 1:
        raise ValueError(f"one tau per table expected, got {taus}")
    tau = float(taus[0])
    targets = np.stack(table["target_probs"].to_numpy()).astype(np.float32)
    lbl = label_metrics(table)

    if model is None:
        model, tokenizer = build_model(seed)
    else:
        model = add_lora(model, seed)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    prefix_ids = tokenizer.encode(core.ASSISTANT_PREFIX, add_special_tokens=False)
    verdict_ids = _verdict_ids(tokenizer)
    device = next(model.parameters()).device

    # Same token ids as judging (BUILD_GUIDE §7); the verdict is predicted at the last position.
    prompt_ids = [
        _prompt_ids(tokenizer, prefix_ids, r.prompt, r.response_x, r.response_y, r.order)
        for r in table.itertuples(index=False)
    ]
    too_long = sum(len(ids) > max_tokens for ids in prompt_ids)
    if too_long:
        raise ValueError(f"{too_long} training rows exceed {max_tokens} tokens; filter first")
    lengths = np.array([len(ids) for ids in prompt_ids])

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        betas=(0.9, 0.999),
        weight_decay=0.0,
    )
    warmup_steps = max(1, round(WARMUP_FRAC * steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_lambda(s, warmup_steps, steps)
    )
    accumulation_steps = effective_batch // micro_batch
    schedule = build_micro_batch_schedule(
        len(table), lengths, seed, steps, effective_batch, micro_batch
    )

    step, schedule_pos = 0, 0
    if (resume_dir / "resume_state.pt").exists():
        step, schedule_pos = load_checkpoint(resume_dir, model, optimizer, scheduler)
        print(f"Resumed from step {step}")

    def forward(sub_idx: np.ndarray) -> Any:
        x, mask, lens, tgt = batch_to_tensors(targets, sub_idx, prompt_ids, pad_id, device)
        h = model.get_decoder()(input_ids=x, attention_mask=mask).last_hidden_state
        last = gather_at_verdict_position(h, lens)
        head = model.get_output_embeddings().weight[verdict_ids]
        z = last.float() @ head.float().T  # (B, 3): never full-vocabulary logits (§10.2)
        return verdict_loss(z, tgt, tau=tau)

    run_dir.mkdir(parents=True, exist_ok=True)
    last_checkpoint = time.time()
    model.train()
    optimizer.zero_grad()
    with open(run_dir / "train_log.jsonl", "a") as log_file:
        while step < steps:
            t_step = time.time()
            batches = schedule[schedule_pos : schedule_pos + accumulation_steps]
            n_examples = sum(len(mb) for mb in batches)
            divisor = accumulation_steps if GRAD_SCALING == "e1" else n_examples
            loss_sum = 0.0
            for mb in batches:
                loss_sum += backward_with_oom_retry(forward, mb, divisor) * len(mb)
            schedule_pos += len(batches)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1

            record = {
                "step": step,
                "loss": loss_sum / n_examples,
                "lr": scheduler.get_last_lr()[0],
                "tokens_per_s": float(sum(lengths[mb].sum() for mb in batches))
                / max(time.time() - t_step, 1e-9),
            }
            if torch.cuda.is_available():
                record["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
            log_file.write(json.dumps(record) + "\n")
            log_file.flush()
            if step % 50 == 0 or step == steps:
                print(f"step {step}/{steps}  loss={record['loss']:.4f}  lr={record['lr']:.2e}")

            if step == stop_at_step:
                save_checkpoint(resume_dir, model, optimizer, scheduler, step, schedule_pos)
                return None
            if step < steps and time.time() - last_checkpoint > checkpoint_every_seconds:
                save_checkpoint(resume_dir, model, optimizer, scheduler, step, schedule_pos)
                last_checkpoint = time.time()
                print(f"  checkpoint saved at step {step}")

    adapter_dir = run_dir / "adapter"
    model.save_pretrained(adapter_dir)
    table.drop(columns=["response_x", "response_y"], errors="ignore").to_parquet(
        run_dir / "train_table.parquet", index=False
    )
    config = {
        "seed": seed,
        "model": getattr(model.config, "_name_or_path", None),
        "n_pairs": int(table["pair_id"].nunique()),
        "n_rows": len(table),
        "steps": steps,
        "effective_batch": effective_batch,
        "micro_batch": micro_batch,
        "grad_scaling": GRAD_SCALING,
        "lr": lr,
        "tau": tau,
        "lora": LORA,
        "warmup_frac": WARMUP_FRAC,
        "min_lr_frac": MIN_LR_FRAC,
        "prompt_version": core.PROMPT_VERSION,
        "seconds": round(time.time() - t_start, 1),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        **run_metadata(),
        **lbl,
        **(extra_config or {}),
    }
    (run_dir / "train_config.json").write_text(json.dumps(config, indent=2))
    print(f"Training complete: {adapter_dir}")
    return adapter_dir
