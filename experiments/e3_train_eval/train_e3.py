"""E3 training entry point; no cross-experiment imports or branch merging required.

On kc/e3-distillation-recipes, export with --prepare-only. On the corrected
kw/e1-gold-rerun branch, run this same file with --train-table PATH. Alternatively,
a checkout containing both builders and posbias.train can build and train directly.
See RUN_E3.md. This script never evaluates or chooses a temperature.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

CONDITIONS = (
    "soft-t1",
    "soft-t2",
    "soft-t4",
    "swapfilter",
    "rand-swapsize",
    "strat-swapsize",
    "strat-within-swapsize",
    "swapavg-soft",
    "swapavg-hard",
)
SOFT_TARGETS = ("soft-t1", "soft-t2", "soft-t4", "swapavg-soft")  # every other condition is one-hot


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    """Write completion/identity metadata last, without exposing a partial JSON file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    os.replace(tmp, path)


def table_digest(table: pd.DataFrame) -> str:
    return hashlib.sha256(table.to_json(orient="split", double_precision=15).encode()).hexdigest()


def load_export(source: Path, condition: str, seed: int) -> tuple[pd.DataFrame, dict]:
    info = json.loads(source.with_suffix(".json").read_text())
    if (info["condition"], info["seed"]) != (condition, seed):
        raise ValueError("export condition/seed does not match requested run")
    if sha256(source) != info["table_sha256"]:
        raise ValueError("exported table hash mismatch")
    return pd.read_parquet(source), info


def provenance() -> dict:
    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    return {
        "git_sha": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "entry_sha256": sha256(Path(__file__)),
    }


def validate(table: pd.DataFrame, tau: float) -> None:
    required = {
        "pair_id",
        "prompt_id",
        "prompt",
        "response_x",
        "response_y",
        "human_label",
        "order",
        "target_probs",
        "tau",
        "treated",
    }
    if not required <= set(table.columns) or table.empty:
        raise ValueError("training table is empty or lacks required columns")
    if table[list(required - {"target_probs"})].isna().any().any():
        raise ValueError("null training metadata/text")
    if table.duplicated(["pair_id", "order"]).any():
        raise ValueError("duplicate presentation keys")
    if set(table["order"]) != {"XY", "YX"}:
        raise ValueError("expected XY and YX orders")
    if not table.groupby("pair_id")["order"].nunique().eq(2).all():
        raise ValueError("every pair must have both orders")
    for col in ("prompt_id", "prompt", "response_x", "response_y", "human_label"):
        if not table.groupby("pair_id")[col].nunique().eq(1).all():
            raise ValueError(f"inconsistent pair metadata: {col}")
    p = np.stack(table["target_probs"].to_numpy())
    if p.shape != (len(table), 3) or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("invalid target probabilities")
    if not np.allclose(p.sum(axis=1), 1, atol=1e-6):
        raise ValueError("target probabilities must sum to one")
    if not table["tau"].eq(tau).all() or table["treated"].any():
        raise ValueError("unexpected E3 tau or treated flags")


def audit_training(run: Path, steps: int) -> dict:
    """Fail a smoke run if the shared trainer did not produce a usable complete adapter."""
    config = json.loads((run / "train_config.json").read_text())
    if config["steps"] != steps:
        raise ValueError("training config step count mismatch")
    records = [json.loads(line) for line in (run / "train_log.jsonl").read_text().splitlines()]
    if [r["step"] for r in records] != list(range(1, steps + 1)):
        raise ValueError("training log has missing or duplicate steps")
    if not all(np.isfinite(r["loss"]) and np.isfinite(r["lr"]) for r in records):
        raise ValueError("non-finite training loss/lr; Soft fallback must be considered")
    if not (run / "adapter/adapter_config.json").is_file() or not (
        (run / "adapter/adapter_model.safetensors").is_file()
        or (run / "adapter/adapter_model.bin").is_file()
    ):
        raise ValueError("adapter configuration or weights missing")
    table = pd.read_parquet(run / "train_table.parquet")
    if len(table) != config["n_rows"]:
        raise ValueError("saved training table size mismatch")
    return {"steps": steps, "first_loss": records[0]["loss"], "last_loss": records[-1]["loss"]}


def within_order_difficulty_strata(
    pool: pd.DataFrame, teacher: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    """Supplementary control: mean of per-order max T=1 slot probabilities.

    Unlike the original content-averaged confidence, this does not directly penalize
    cross-order disagreement. It is a certainty proxy, not an independent measure of
    difficulty. Keep the full pool (including ties), length bins and sampling unchanged.
    """
    from subsets import assign_quantile_bins, quantile_cuts, swap_consistent_pair_ids
    from training_table import build_soft_table

    # Reuse the builder's key, score and exact E1 Text/teacher verdict checks.
    soft = build_soft_table(pool, teacher, 1.0)
    per_order = np.stack(soft["target_probs"].to_numpy()).max(axis=1)
    conf = soft.assign(conf=per_order).groupby("pair_id")["conf"].mean()
    pairs = pool.drop_duplicates("pair_id").set_index("pair_id").sort_index()
    out = pd.DataFrame(
        {
            "conf": conf.reindex(pairs.index),
            "len_diff": (pairs["response_x"].str.len() - pairs["response_y"].str.len()).abs(),
            "teacher_swap_consistent": pairs.index.isin(swap_consistent_pair_ids(pool)),
        },
        index=pairs.index,
    )
    cuts = {
        "conf_quintile_cuts": quantile_cuts(out["conf"], 5),
        "len_diff_tercile_cuts": quantile_cuts(out["len_diff"], 3),
    }
    out["conf_bin"] = assign_quantile_bins(out["conf"], cuts["conf_quintile_cuts"])
    out["len_bin"] = assign_quantile_bins(out["len_diff"], cuts["len_diff_tercile_cuts"])
    out["stratum"] = out["conf_bin"] * 3 + out["len_bin"]
    return out.reset_index(), cuts


def build(args) -> tuple[pd.DataFrame, dict]:
    # Lazy imports allow file-based training without the e3_training_tables builders.
    try:
        from subsets import (
            difficulty_strata,
            jaccard,
            random_subset_pair_ids,
            stratified_subset_pair_ids,
            swap_consistent_pair_ids,
        )
        from training_table import (
            build_soft_table,
            build_swapavg_table,
            load_text_pool,
            restrict_to_pairs,
        )
    except ModuleNotFoundError as exc:
        raise ValueError(
            "builders missing: prepare on kc with this file beside its builders"
        ) from exc

    paths = [args.pairs, *args.text_tables]
    needs_teacher = args.condition.startswith(("soft-", "swapavg-")) or args.condition in (
        "strat-swapsize", "strat-within-swapsize"
    )
    if needs_teacher:
        paths.append(args.teacher)
    for path in paths:
        if not path.is_file():
            raise ValueError(f"missing input: {path}")
    pairs = pd.read_parquet(args.pairs)
    pool = load_text_pool(pairs, args.n_pairs, [str(p) for p in args.text_tables])
    if not set(pool["pair_id"]) <= set(pairs.loc[pairs["split"] == "train", "pair_id"]):
        raise ValueError("non-training pairs in pool")
    info = {"pool_n_pairs": int(pool["pair_id"].nunique())}
    if args.condition.startswith("soft-"):
        table = build_soft_table(pool, pd.read_parquet(args.teacher), float(args.condition[-1]))
    elif args.condition.startswith("swapavg-"):
        table = build_swapavg_table(
            pool, pd.read_parquet(args.teacher), hard=args.condition == "swapavg-hard"
        )
    else:
        swap = swap_consistent_pair_ids(pool)
        if not swap:
            raise ValueError("SwapFilter is empty")
        ids = swap
        if args.condition == "rand-swapsize":
            ids = random_subset_pair_ids(pool["pair_id"], len(swap), args.seed)
        elif args.condition in ("strat-swapsize", "strat-within-swapsize"):
            strata_builder = (
                within_order_difficulty_strata
                if args.condition == "strat-within-swapsize"
                else difficulty_strata
            )
            strata, cuts = strata_builder(pool, pd.read_parquet(args.teacher))
            ids = stratified_subset_pair_ids(strata, swap, args.seed)
            counts = (
                strata.assign(
                    swap=strata["pair_id"].isin(swap), selected=strata["pair_id"].isin(ids)
                )
                .groupby("stratum")
                .agg(n=("pair_id", "size"), swap=("swap", "sum"), selected=("selected", "sum"))
            )
            if not counts["swap"].equals(counts["selected"]):
                raise ValueError("stratum counts do not match SwapFilter")
            info.update(cuts=cuts, strata=counts.reset_index().to_dict("records"))
            if args.condition == "strat-within-swapsize":
                marked = strata.assign(
                    selected=strata["pair_id"].isin(ids),
                    swap=strata["pair_id"].isin(swap),
                )
                summaries = {}
                for name, group in (
                    ("pool", marked),
                    ("swapfilter", marked.loc[marked["swap"]]),
                    ("selected", marked.loc[marked["selected"]]),
                ):
                    summaries[name] = {
                        "n_pairs": len(group),
                        "confidence_mean": float(group["conf"].mean()),
                        "confidence_quantiles": group["conf"].quantile(
                            [0, 0.2, 0.4, 0.5, 0.6, 0.8, 1]
                        ).tolist(),
                        "len_diff_mean": float(group["len_diff"].mean()),
                        "len_diff_quantiles": group["len_diff"].quantile(
                            [0, 1 / 3, 0.5, 2 / 3, 1]
                        ).tolist(),
                        "swap_consistent_fraction": float(group["swap"].mean()),
                    }
                info.update(
                    confidence_method="mean_per_order_max_t1",
                    confidence_formula="0.5 * (max(p_XY) + max(p_YX)); slots FIRST,SECOND,TIE",
                    candidate_pool="full_text_pool_including_ties",
                    diagnostic_quantiles={
                        "confidence": [0, 0.2, 0.4, 0.5, 0.6, 0.8, 1],
                        "len_diff": [0, 1 / 3, 0.5, 2 / 3, 1],
                    },
                    selection_diagnostics=summaries,
                )
        table = restrict_to_pairs(pool, ids)
        info.update(
            swapfilter_n_pairs=len(swap),
            jaccard_with_swapfilter=jaccard(ids, swap),
            overlap_with_swapfilter=len(set(ids) & set(swap)),
        )
        if len(ids) != len(swap):
            raise ValueError("subset size differs from SwapFilter")
        if args.condition != "swapfilter":
            info["selection_seed"] = (
                int(hashlib.sha1(f"select|{args.seed}".encode()).hexdigest(), 16) % 2**32
            )
    info["inputs"] = [{"path": str(p), "sha256": sha256(p)} for p in paths]
    return table, info


def diagnostics(table: pd.DataFrame) -> dict:
    from posbias import metrics

    p = np.stack(table["target_probs"].to_numpy())
    slots = np.array(["FIRST", "SECOND", "TIE"])[p.argmax(axis=1)]
    point = metrics.compute_metrics(table.assign(target_slot=slots), "target_slot")
    return {
        **{
            f"label_{key}": point[key]
            for key in ("B_pos", "A", "F_flip", "tie_rate", "decisive_pair_coverage")
        },
        "label_expected_B_pos": float((p[:, 0] - p[:, 1]).mean()),
        "target_mean_p_tie": float(p[:, 2].mean()),
        "target_mean_max_prob": float(p.max(axis=1).mean()),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--condition", required=True, choices=CONDITIONS)
    ap.add_argument("--seed", required=True, type=int, choices=[0, 1, 2])
    ap.add_argument("--pairs", type=Path, default=Path("data/pairs_v1.parquet"))
    ap.add_argument("--teacher", type=Path, default=Path("data/teacher_v1/train.parquet"))
    ap.add_argument(
        "--text-tables",
        type=Path,
        nargs=3,
        default=[Path(f"runs/e1/text__s{s}/train_table.parquet") for s in range(3)],
    )
    ap.add_argument("--n-pairs", type=int, default=8000)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--effective-batch", type=int, default=32)
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--runs-root", type=Path, default=Path("runs/e3"))
    ap.add_argument("--export-root", type=Path, default=Path("data/e3_tables"))
    ap.add_argument(
        "--skip-prepared", action="store_true", help="verify and reuse an identical exported table"
    )
    ap.add_argument(
        "--skip-completed",
        action="store_true",
        help="audit and skip an identical completed training run",
    )
    ap.add_argument("--stop-at-step", type=int, help="smoke-only: save a checkpoint and exit")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--train-table", type=Path, help="full table exported by --prepare-only")
    args = ap.parse_args(argv)
    try:
        if min(args.steps, args.effective_batch, args.micro_batch, args.n_pairs) < 1:
            raise ValueError("counts must be positive")
        if args.effective_batch % args.micro_batch or not np.isfinite(args.lr) or args.lr <= 0:
            raise ValueError("invalid batch sizes or learning rate")
        if args.stop_at_step is not None and not 0 < args.stop_at_step < args.steps:
            raise ValueError("stop-at-step must be between 1 and steps-1")
        run = args.runs_root / f"{args.condition}__s{args.seed}"
        completed = (run / "train_config.json").exists()
        if (
            not args.prepare_only
            and (completed or (run / "adapter").exists())
            and not args.skip_completed
        ):
            raise ValueError(f"finished run exists; will not overwrite: {run}")
        if not args.prepare_only and (run / "adapter").exists() and not completed:
            raise ValueError(f"partial adapter without completion config; inspect {run}")
        tau = float(args.condition[-1]) if args.condition.startswith("soft-") else 1.0
        if args.train_table:
            source = args.train_table
            table, info = load_export(source, args.condition, args.seed)
        else:
            table, info = build(args)
            info.update(condition=args.condition, seed=args.seed, builder_provenance=provenance())
        validate(table, tau)
        if (
            args.condition not in SOFT_TARGETS
            and not np.isin(np.stack(table["target_probs"]), [0, 1]).all()
        ):
            raise ValueError("hard condition must have one-hot targets")
        info.update(
            diagnostics(table), n_pairs=int(table["pair_id"].nunique()), n_rows=len(table), tau=tau
        )
        if args.prepare_only:
            export = args.export_root / f"{args.condition}__s{args.seed}.parquet"
            if export.exists() or export.with_suffix(".json").exists():
                if args.skip_prepared:
                    previous, saved = load_export(export, args.condition, args.seed)
                    if (
                        table_digest(previous) != table_digest(table)
                        or saved["inputs"] != info["inputs"]
                    ):
                        raise ValueError(f"existing export differs from current inputs: {export}")
                    print(f"Verified existing export: {export}")
                    return
                raise ValueError(f"export already exists: {export}")
            export.parent.mkdir(parents=True, exist_ok=True)
            table.to_parquet(export, index=False)
            info["table_sha256"] = sha256(export)
            write_json(export.with_suffix(".json"), info)
            print(f"Prepared {export}; no model loaded")
            return
        try:
            from posbias import train as trainer
        except ImportError as exc:
            raise ValueError(
                "shared trainer missing; use corrected kw/e1-gold-rerun with --train-table"
            ) from exc
        if trainer.GRAD_SCALING != "mean":
            raise ValueError("requires corrected shared trainer with GRAD_SCALING='mean'")
        formal = args.runs_root.resolve() == Path("runs/e3").resolve()
        settings = {
            "steps": args.steps,
            "effective_batch": args.effective_batch,
            "micro_batch": args.micro_batch,
            "lr": args.lr,
        }
        if formal and (
            settings != {"steps": 500, "effective_batch": 32, "micro_batch": 2, "lr": 1e-4}
            or info["pool_n_pairs"] != 8000
        ):
            raise ValueError("nonstandard budget/pool: use --runs-root runs/e3_smoke")
        if formal and args.stop_at_step is not None:
            raise ValueError("stop-at-step is restricted to smoke runs")
        from posbias import core

        training_provenance = provenance()
        if formal and training_provenance["git_dirty"]:
            raise ValueError(
                "commit code before formal training; smoke runs may use a dirty checkout"
            )
        info.update(
            experiment="e3",
            epochs=args.steps * args.effective_batch / len(table),
            training_provenance=training_provenance,
        )
        # Pin the exact table and budget before starting; never resume with different inputs.
        run.mkdir(parents=True, exist_ok=True)
        identity = {
            "condition": args.condition,
            "seed": args.seed,
            **settings,
            "table_hash": table_digest(table),
            "trainer_sha256": sha256(Path(trainer.__file__)),
            "entry_sha256": training_provenance["entry_sha256"],
            "model": trainer.STUDENT,
            "prompt_version": core.PROMPT_VERSION,
        }
        identity_path = run / "e3_input.json"
        if identity_path.exists():
            if json.loads(identity_path.read_text()) != identity:
                raise ValueError("run inputs/settings/code changed; use a new run directory")
        elif any(run.iterdir()):
            raise ValueError("existing run has no E3 input identity; use a new run directory")
        else:
            write_json(identity_path, identity)
        if completed:
            cfg = json.loads((run / "train_config.json").read_text())
            expected = {
                "condition": args.condition,
                "seed": args.seed,
                **settings,
                "grad_scaling": "mean",
            }
            if any(cfg.get(key) != value for key, value in expected.items()):
                raise ValueError(f"completed training settings differ: {run}")
            print(f"Skipping verified complete training: {run}; {audit_training(run, args.steps)}")
            return
        checkpoint = run / "resume/resume_state.pt"
        log = run / "train_log.jsonl"
        if log.exists():
            if not checkpoint.exists():
                raise ValueError("partial log without checkpoint; use a new run directory")
            import torch

            step = torch.load(checkpoint, map_location="cpu", weights_only=False)["step"]
            # A killed process can leave a partial last line after the saved checkpoint.
            records = []
            lines = log.read_text().splitlines()
            for i, line in enumerate(lines):
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    if i != len(lines) - 1:
                        raise ValueError("malformed training log before final line") from None
            kept = [r for r in records if r["step"] <= step]
            if [r["step"] for r in kept] != list(range(1, step + 1)):
                raise ValueError("checkpoint log has gaps or duplicates")
            log.write_text("".join(json.dumps(r) + "\n" for r in kept))
        print(f"Training {args.condition} s{args.seed}: {info['n_pairs']} pairs, tau={tau}")
        result = trainer.train(
            table, run, args.seed, **settings, extra_config=info, stop_at_step=args.stop_at_step
        )
        if result is not None:
            print(f"Training audit passed: {audit_training(run, args.steps)}")
    except (ValueError, FileNotFoundError, KeyError) as exc:
        ap.exit(2, f"E3: {exc}\n")


if __name__ == "__main__":
    main()
