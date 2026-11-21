"""Build and check the E3 Soft(T) tables (E3_BUILD_PLAN A1; BUILD_GUIDE §9.3, §9.8): soft-t1,
soft-t2 and soft-t4, from the frozen teacher's train log-probs on the exact E1 Text pool.

Writes nothing. The trainer will call build_soft_table and save train_table.parquet in each run
folder (BUILD_GUIDE §4.3). This script only proves the tables are right and prints the
diagnostics that will go into train_config.json. Soft tables do not depend on the seed: all three
seeds of a condition train on the same table.

Argmax label metrics (label_B_pos, label_A, label_F_flip, tie rate) equal the Text pool's for every
T, because dividing by T never changes the argmax and the teacher's argmax is the Text target.
What changes with T is label_expected_B_pos and the target_* statistics.

  uv run python experiments/kc-e3/03_build_soft_tables.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

import selfcheck
from training_table import (
    KEYS,
    TEACHER_TRAIN,
    build_soft_table,
    label_metrics,
    load_text_pool,
    target_slots,
    target_stats,
    validate_table,
)

TEMPERATURES = (1.0, 2.0, 4.0)
STEPS, EFFECTIVE_BATCH = 500, 32  # E1 run configs (D4)
ARGMAX_METRICS = ("label_B_pos", "label_A", "label_F_flip", "label_tie_rate")


def _summary(table: pd.DataFrame) -> dict:
    return {
        "n_pairs": int(table["pair_id"].nunique()),
        "n_rows": len(table),
        "tau": float(table["tau"].iloc[0]),
        "epochs": STEPS * EFFECTIVE_BATCH / len(table),
        **label_metrics(table),
        **target_stats(table),
    }


def main() -> None:
    selfcheck.run_all()

    pairs = pd.read_parquet("data/pairs_v1.parquet")
    pool = load_text_pool(pairs)
    teacher = pd.read_parquet(TEACHER_TRAIN)
    print(
        f"E1 Text pool: {pool['pair_id'].nunique()} pairs, {len(pool)} rows; teacher train scores: "
        f"{teacher['pair_id'].nunique()} pairs, {len(teacher)} rows"
    )

    text = _summary(pool)
    report = {"text_pool": text}
    previous_top = None
    for t in TEMPERATURES:
        soft = build_soft_table(pool, teacher, t)
        again = build_soft_table(pool, teacher, t)
        probs = np.stack(soft["target_probs"].to_numpy())
        assert np.array_equal(probs, np.stack(again["target_probs"].to_numpy())), "not reproducible"

        validate_table(soft)
        assert soft[KEYS].equals(pool[KEYS]), "rows or row order differ from the Text pool"
        for col in ("prompt_id", "prompt", "response_x", "response_y", "human_label"):
            assert soft[col].equals(pool[col]), f"{col} differs from the Text pool"
        assert np.allclose(probs.sum(axis=1), 1.0) and (probs > 0).all()
        assert set(soft["tau"]) == {t} and not soft["treated"].any()
        assert (target_slots(soft).to_numpy() == target_slots(pool).to_numpy()).all()

        summary = _summary(soft)
        for key in ARGMAX_METRICS:
            assert summary[key] == text[key], f"T={t}: {key} differs from Text"
        if previous_top is not None:
            assert summary["target_mean_max_prob"] < previous_top, "higher T must flatten targets"
        previous_top = summary["target_mean_max_prob"]
        report[f"soft-t{t:g}"] = summary

    print(json.dumps(report, indent=2))
    print(
        "\nAll checks passed. Soft tables keep the Text pool's rows and argmax; only the target "
        "spread (expected label bias, tie mass, top probability) changes with T."
    )


if __name__ == "__main__":
    main()
