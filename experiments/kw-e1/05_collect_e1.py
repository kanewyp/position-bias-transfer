"""E1 analysis (BUILD_GUIDE §12.2, §12.4): paired cluster bootstrap for the transmission
statistic T = (B_pos(Text) - B_pos(Gold)) - B_pos(Teacher) on test, plus Text-Base and Text-Gold.
Reads runs/e1/{base,teacher}__s0 and gold/text__s0..s2 eval/test/presentations.parquet.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from posbias import metrics

SPLIT = "test"
N_BOOT = 2000
CI = 0.95
SEEDS = (0, 1, 2)


def _load_pair_table(condition: str, seed: int | None = None) -> pd.DataFrame:
    suffix = f"__s{seed}" if seed is not None else "__s0"
    path = Path(f"runs/e1/{condition}{suffix}/eval/{SPLIT}/presentations.parquet")
    pres = pd.read_parquet(path)
    return metrics.pair_table(pres, "greedy_slot")


def paired_bootstrap_transmission(
    base_t: pd.DataFrame,
    teacher_t: pd.DataFrame,
    gold_ts: list[pd.DataFrame],
    text_ts: list[pd.DataFrame],
    n_boot: int = N_BOOT,
    seed: int = 0,
    ci: float = CI,
) -> dict:
    """Paired cluster bootstrap (BUILD_GUIDE §12.2): one resample of prompt_id clusters per
    replicate, applied identically to every run being compared (asserted to share the same
    pair_id set first). A condition's per-replicate value is the mean over its seeds (§12.3)."""
    tables = {"base": base_t, "teacher": teacher_t}
    tables.update({f"gold_s{i}": t for i, t in enumerate(gold_ts)})
    tables.update({f"text_s{i}": t for i, t in enumerate(text_ts)})

    ref_pair_ids = set(teacher_t["pair_id"])
    for name, t in tables.items():
        if set(t["pair_id"]) != ref_pair_ids:
            raise ValueError(f"{name} does not share the reference pair set with teacher")

    indexed = {name: t.set_index("pair_id") for name, t in tables.items()}
    prompt_to_pairs = teacher_t.groupby("prompt_id")["pair_id"].apply(list).to_dict()
    prompt_ids = list(prompt_to_pairs)

    rng = np.random.default_rng(seed)
    point_b_pos = {name: metrics.metrics_from_pairs(t)["B_pos"] for name, t in tables.items()}
    point_gold = float(np.mean([point_b_pos[f"gold_s{i}"] for i in range(len(gold_ts))]))
    point_text = float(np.mean([point_b_pos[f"text_s{i}"] for i in range(len(text_ts))]))
    point = {
        "B_pos_base": point_b_pos["base"],
        "B_pos_teacher": point_b_pos["teacher"],
        "B_pos_gold": point_gold,
        "B_pos_text": point_text,
        "text_minus_base": point_text - point_b_pos["base"],
        "text_minus_gold": point_text - point_gold,
        "T_transmission": (point_text - point_gold) - point_b_pos["teacher"],
    }

    rep_T, rep_text_minus_base, rep_text_minus_gold = [], [], []
    for _ in range(n_boot):
        picks = rng.integers(len(prompt_ids), size=len(prompt_ids))
        selected = [pid for k in picks for pid in prompt_to_pairs[prompt_ids[k]]]
        rep_b_pos = {
            name: metrics.metrics_from_pairs(t.loc[selected].reset_index())["B_pos"]
            for name, t in indexed.items()
        }
        gold_mean = float(np.mean([rep_b_pos[f"gold_s{i}"] for i in range(len(gold_ts))]))
        text_mean = float(np.mean([rep_b_pos[f"text_s{i}"] for i in range(len(text_ts))]))
        rep_T.append((text_mean - gold_mean) - rep_b_pos["teacher"])
        rep_text_minus_base.append(text_mean - rep_b_pos["base"])
        rep_text_minus_gold.append(text_mean - gold_mean)

    lo_q, hi_q = (1 - ci) / 2, 1 - (1 - ci) / 2

    def _ci(reps: list[float]) -> tuple[float, float]:
        arr = np.asarray(reps)
        return float(np.quantile(arr, lo_q)), float(np.quantile(arr, hi_q))

    point["T_ci95"] = _ci(rep_T)
    point["text_minus_base_ci95"] = _ci(rep_text_minus_base)
    point["text_minus_gold_ci95"] = _ci(rep_text_minus_gold)

    t_lo, t_hi = point["T_ci95"]
    teacher_sign = 1 if point["B_pos_teacher"] >= 0 else -1
    if t_lo > 0 and t_hi > 0:
        excludes_zero, sign_T = True, 1
    elif t_lo < 0 and t_hi < 0:
        excludes_zero, sign_T = True, -1
    else:
        excludes_zero, sign_T = False, 0
    if not excludes_zero:
        point["transmission_verdict"] = "transmitted (CI includes 0)"
    elif teacher_sign * sign_T > 0:
        point["transmission_verdict"] = "amplified"
    else:
        point["transmission_verdict"] = "attenuated"
    return point


def main() -> None:
    base_t = _load_pair_table("base")
    teacher_t = _load_pair_table("teacher")
    gold_ts = [_load_pair_table("gold", s) for s in SEEDS]
    text_ts = [_load_pair_table("text", s) for s in SEEDS]

    result = paired_bootstrap_transmission(base_t, teacher_t, gold_ts, text_ts)

    Path("reports").mkdir(exist_ok=True)
    with open("reports/e1_table.json", "w") as f:
        json.dump(result, f, indent=2)

    print(f"B_pos  base={result['B_pos_base']:+.4f}  teacher={result['B_pos_teacher']:+.4f}  "
          f"gold={result['B_pos_gold']:+.4f}  text={result['B_pos_text']:+.4f}")
    lo, hi = result["text_minus_base_ci95"]
    print(f"Text - Base:  {result['text_minus_base']:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")
    lo, hi = result["text_minus_gold_ci95"]
    print(f"Text - Gold:  {result['text_minus_gold']:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")
    lo, hi = result["T_ci95"]
    print(f"Transmission T = (Text-Gold) - Teacher: {result['T_transmission']:+.4f}  "
          f"95% CI [{lo:+.4f}, {hi:+.4f}]  -> {result['transmission_verdict']}")
    print("\nWrote reports/e1_table.json")


if __name__ == "__main__":
    main()