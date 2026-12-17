"""Shared LoRA trainer for E1's Gold and Text conditions (BUILD_GUIDE §10). Hard labels only
(tau=1); later E3 Soft(T) conditions reuse this same loop, differing only in the training table
and tau.

Usage:
  uv run python experiments/e1_transmission/03_train.py --condition gold --seed 0
  uv run python experiments/e1_transmission/03_train.py --condition text --seed 0
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from posbias import core, metrics
from posbias.judge import _prompt_ids, _verdict_ids, gather_at_verdict_position
from training_table import build_gold_table, build_text_table

STUDENT = "Qwen/Qwen2.5-1.5B-Instruct"
N_PAIRS = 8_000  # D4
S_STEPS = 500  # D4
E_BATCH = 32  # D4
LR = 1e-4  # D11
MICRO_BATCH = 4  # not specified by BUILD_GUIDE (GPU-memory-dependent); lower if you hit OOM
WARMUP_FRAC = 0.03
MIN_LR_FRAC = 0.10
CHECKPOINT_EVERY_SECONDS = 30 * 60
MAX_TOKENS = 2048 + 16


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(seed: int) -> tuple[Any, Any]:
    tok = AutoTokenizer.from_pretrained(STUDENT)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            STUDENT, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
    except TypeError:  # older transformers
        model = AutoModelForCausalLM.from_pretrained(
            STUDENT, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        )
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    set_all_seeds(seed)  # BUILD_GUIDE §10.1: seed BEFORE wrapping with PEFT
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(device), tok


def verdict_loss(logits: torch.Tensor, target_probs: torch.Tensor, tau: float) -> torch.Tensor:
    """BUILD_GUIDE §10.3: loss = tau^2 * sum_k p_k * (log p_k - log_softmax(logits/tau)_k),
    averaged over the batch. Hard labels (one-hot target_probs, tau=1) reduce to cross-entropy."""
    logp_model = torch.log_softmax(logits.float() / tau, dim=-1)
    entropy_term = torch.special.xlogy(target_probs, target_probs).sum(dim=-1)
    cross_term = (target_probs * logp_model).sum(dim=-1)
    return (tau**2 * (entropy_term - cross_term)).mean()


def lr_lambda(step: int, warmup_steps: int, total_steps: int, min_ratio: float = MIN_LR_FRAC) -> float:
    if step < warmup_steps:
        return step / max(1, warmup_steps)
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return min_ratio + (1 - min_ratio) * cosine


def make_epoch_micro_batches(
    n_rows: int, rng: np.random.Generator, micro_batch: int, lengths: np.ndarray
) -> list[np.ndarray]:
    """BUILD_GUIDE §10.5: permute, chunk into groups of 64*micro_batch, sort each chunk by
    length, split into micro-batches, then shuffle the micro-batch order."""
    group_size = 64 * micro_batch
    order = rng.permutation(n_rows)
    micro_batches = []
    for start in range(0, n_rows, group_size):
        chunk = order[start : start + group_size]
        chunk = chunk[np.argsort(lengths[chunk])]
        for mb_start in range(0, len(chunk), micro_batch):
            mb = chunk[mb_start : mb_start + micro_batch]
            if len(mb):
                micro_batches.append(mb)
    rng.shuffle(micro_batches)
    return micro_batches


def build_micro_batch_schedule(
    n_rows: int, lengths: np.ndarray, seed: int, s_steps: int, e_batch: int, micro_batch: int
) -> list[np.ndarray]:
    """Concatenate epochs (BUILD_GUIDE §10.5: "continue across epochs") until S*E examples are
    scheduled, using one rng across epochs so each epoch's shuffle differs but is reproducible."""
    rng = np.random.default_rng(seed)
    target_examples = s_steps * e_batch
    schedule: list[np.ndarray] = []
    consumed = 0
    while consumed < target_examples:
        for mb in make_epoch_micro_batches(n_rows, rng, micro_batch, lengths):
            schedule.append(mb)
            consumed += len(mb)
            if consumed >= target_examples:
                break
    return schedule


def batch_to_tensors(
    table: pd.DataFrame, idx: np.ndarray, prompt_ids_col: list, pad_id: int, device: str
):
    lengths = [len(prompt_ids_col[i]) for i in idx]
    max_len = max(lengths)
    x = torch.full((len(idx), max_len), pad_id, dtype=torch.long)
    mask = torch.zeros_like(x)
    for j, i in enumerate(idx):
        ids = prompt_ids_col[i]
        x[j, : len(ids)] = torch.tensor(ids)
        mask[j, : len(ids)] = 1
    targets = torch.tensor(np.stack(table["target_probs"].to_numpy()[idx]), dtype=torch.float32)
    return x.to(device), mask.to(device), torch.tensor(lengths, device=device), targets.to(device)


def backward_with_oom_retry(forward_fn, idx: np.ndarray, total_divisor: float) -> float:
    """Run forward_fn(idx) -> loss (mean over idx) and backward it with weight len(idx)/total_divisor.
    On CUDA OOM, recursively halve idx and retry each half with a correspondingly scaled weight, so
    the TOTAL gradient contribution across all pieces is mathematically IDENTICAL to running idx as
    one batch. No example is ever skipped or re-weighted differently -- required for BUILD_GUIDE
    §10.4's matched-budget comparison across conditions/seeds to stay valid even if a transient OOM
    forces a smaller physical batch size.
    """
    weight = len(idx) / total_divisor
    try:
        loss = forward_fn(idx)
        (loss * weight).backward()
        return float(loss.item())
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(idx) <= 1:
            raise RuntimeError(
                "OOM even at a single example; this sequence length exceeds the VM's GPU "
                "memory regardless of batch size. Recreate the VM with more memory (g2-standard-8)."
            ) from None
        mid = len(idx) // 2
        left, right = idx[:mid], idx[mid:]
        loss_left = backward_with_oom_retry(forward_fn, left, total_divisor)
        loss_right = backward_with_oom_retry(forward_fn, right, total_divisor)
        return (loss_left * len(left) + loss_right * len(right)) / len(idx)


def save_checkpoint(path: Path, model: Any, optimizer: Any, scheduler: Any, step: int, schedule_pos: int) -> None:
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path / "adapter")
    torch.save(
        {
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "step": step,
            "schedule_pos": schedule_pos,
            "rng_python": random.getstate(),
            "rng_numpy": np.random.get_state(),
            "rng_torch": torch.get_rng_state(),
        },
        path / "resume_state.pt",
    )


def load_checkpoint(path: Path, optimizer: Any, scheduler: Any) -> tuple[int, int]:
    state = torch.load(path / "resume_state.pt", map_location="cpu", weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    random.setstate(state["rng_python"])
    np.random.set_state(state["rng_numpy"])
    torch.set_rng_state(state["rng_torch"])
    return state["step"], state["schedule_pos"]


def label_metrics(table: pd.DataFrame) -> dict:
    """BUILD_GUIDE §9.8: label-side B_pos/A/F_flip using the argmax target as 'the verdict'."""
    verdict = table["target_probs"].apply(lambda p: ["FIRST", "SECOND", "TIE"][int(np.argmax(p))])
    pres = table.assign(greedy_slot=verdict)
    point = metrics.compute_metrics(pres, "greedy_slot")
    return {"label_B_pos": point["B_pos"], "label_A": point["A"], "label_F_flip": point["F_flip"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", choices=["gold", "text"], required=True)
    ap.add_argument("--seed", type=int, required=True, choices=[0, 1, 2])
    ap.add_argument("--n-pairs", type=int, default=N_PAIRS)
    ap.add_argument("--steps", type=int, default=S_STEPS)
    ap.add_argument("--effective-batch", type=int, default=E_BATCH)
    ap.add_argument("--micro-batch", type=int, default=MICRO_BATCH)
    ap.add_argument("--lr", type=float, default=LR)
    args = ap.parse_args()

    run_dir = Path(f"runs/e1/{args.condition}__s{args.seed}")
    resume_dir = run_dir / "resume"
    t_start = time.time()

    # 1) training table (BUILD_GUIDE §9.1-9.2)
    pairs = pd.read_parquet("data/pairs_v1.parquet")
    train_pairs = pairs.loc[pairs["split"] == "train"]
    if args.condition == "gold":
        table = build_gold_table(train_pairs, args.n_pairs)
    else:
        table = build_text_table(train_pairs, args.n_pairs, "data/teacher_v1/train.parquet")
    table = table.reset_index(drop=True)
    tau = float(table["tau"].iloc[0])
    lbl = label_metrics(table)

    # 2) model + tokenizer
    model, tok = build_model(args.seed)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    prefix_ids = tok.encode(core.ASSISTANT_PREFIX, add_special_tokens=False)
    verdict_ids = _verdict_ids(tok)
    device = next(model.parameters()).device

    # 3) tokenize every row once (same routine as judging, BUILD_GUIDE §7)
    prompt_ids_col = [
        _prompt_ids(tok, prefix_ids, r.prompt, r.response_x, r.response_y, r.order)
        for r in table.itertuples(index=False)
    ]
    too_long = [i for i, ids in enumerate(prompt_ids_col) if len(ids) > MAX_TOKENS]
    if too_long:
        raise ValueError(f"{len(too_long)} training rows exceed {MAX_TOKENS} tokens; filter first")
    lengths_arr = np.array([len(ids) for ids in prompt_ids_col])

    # 4) optimizer + schedule (BUILD_GUIDE §10.4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
    warmup_steps = max(1, round(WARMUP_FRAC * args.steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_lambda(step, warmup_steps, args.steps)
    )
    accumulation_steps = max(1, args.effective_batch // args.micro_batch)

    # 5) micro-batch schedule (BUILD_GUIDE §10.5)
    schedule = build_micro_batch_schedule(
        len(table), lengths_arr, args.seed, args.steps, args.effective_batch, args.micro_batch
    )

    step, schedule_pos = 0, 0
    if (resume_dir / "resume_state.pt").exists():
        step, schedule_pos = load_checkpoint(resume_dir, optimizer, scheduler)
        print(f"Resumed from step {step}, schedule position {schedule_pos}")

    run_dir.mkdir(parents=True, exist_ok=True)
    last_checkpoint = time.time()
    with open(run_dir / "train_log.jsonl", "a") as log_file:
        model.train()
        micro_in_step = 0
        optimizer.zero_grad()
        last_loss = None
        while step < args.steps and schedule_pos < len(schedule):
            idx = schedule[schedule_pos]
            schedule_pos += 1

            def _forward(sub_idx: np.ndarray) -> torch.Tensor:
                x_sub, mask_sub, lengths_sub, targets_sub = batch_to_tensors(
                    table, sub_idx, prompt_ids_col, pad_id, device
                )
                h = model.get_decoder()(input_ids=x_sub, attention_mask=mask_sub).last_hidden_state
                last = gather_at_verdict_position(h, lengths_sub)
                lm_head_weight = model.get_output_embeddings().weight[verdict_ids]
                z = last.float() @ lm_head_weight.float().T  # (B, 3): never full vocab
                return verdict_loss(z, targets_sub, tau=tau)

            last_loss = backward_with_oom_retry(_forward, idx, accumulation_steps)
            micro_in_step += 1

            if micro_in_step == accumulation_steps:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                micro_in_step = 0
                step += 1
                log_file.write(
                    json.dumps({"step": step, "loss": last_loss, "lr": scheduler.get_last_lr()[0]}) + "\n"
                )
                log_file.flush()
                if step % 50 == 0 or step == args.steps:
                    print(f"step {step}/{args.steps}  loss={last_loss:.4f}  lr={scheduler.get_last_lr()[0]:.2e}")

            if time.time() - last_checkpoint > CHECKPOINT_EVERY_SECONDS:
                save_checkpoint(resume_dir, model, optimizer, scheduler, step, schedule_pos)
                last_checkpoint = time.time()
                print(f"  checkpoint saved at step {step}")

    # 6) final adapter + config (BUILD_GUIDE §4.3)
    adapter_dir = run_dir / "adapter"
    model.save_pretrained(adapter_dir)
    table.drop(columns=["response_x", "response_y"]).to_parquet(run_dir / "train_table.parquet", index=False)
    config = {
        "condition": args.condition,
        "seed": args.seed,
        "model": STUDENT,
        "n_pairs": args.n_pairs,
        "steps": args.steps,
        "effective_batch": args.effective_batch,
        "micro_batch": args.micro_batch,
        "lr": args.lr,
        "prompt_version": core.PROMPT_VERSION,
        "seconds": round(time.time() - t_start, 1),
        **lbl,
    }
    (run_dir / "train_config.json").write_text(json.dumps(config, indent=2))
    print(f"Training complete: {adapter_dir}")


if __name__ == "__main__":
    main()