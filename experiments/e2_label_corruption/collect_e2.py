"""E2 read-outs (BUILD_GUIDE §12.2-12.4, §14) from the run folders.

Reads runs/e2/{dir,noise}-q{25,50,75,100}__s{0..5}/eval/<split>/ and, for q = 0, the E1 Gold
runs runs/e1/gold__s{0..5}/eval/<split>/ (s3-s5 added 2026-11-25/27, docs/decisions.md). Missing runs are skipped with a warning, so it can be
run on a partial sweep. Writes reports/e2_<split>.json and prints the tables.

  - per condition: seed-mean B_pos, F_flip and A, with across-seed SD and a 95% CI;
  - E_pos(q) = B_pos(dir, q) - B_pos(noise, q), with a paired CI and per-seed values (dir s_i
    and noise s_i share their treated pairs and training seed) and a seed-level t interval;
  - the OLS slope of student B_pos on training-label B_pos (bootstrap CI), Spearman rho and
    the monotonic flag of the directional curve (strict, as pre-registered, plus non-decreasing,
    because the directional curve saturates at B_pos = 1).

CIs come from a paired, prompt-clustered bootstrap: one set of resampled clusters per replicate,
applied to every run (§12.2), and a condition's replicate value is the mean over its seeds
(§12.3). They cover test-set noise only; the seed SD is reported next to them (reports/e1.md §3).

Usage:
  uv run python experiments/e2_label_corruption/collect_e2.py --split test
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from posbias import metrics

MODES = ("dir", "noise")
DOSES = (25, 50, 75, 100)
SEEDS = (0, 1, 2, 3, 4, 5)
# Two-sided 97.5% Student-t quantiles by df, for the seed-level E_pos interval.
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306}
TRACKED = ("B_pos", "F_flip", "A")
CONDITIONS = ("gold", *(f"{m}-q{q}" for m in MODES for q in DOSES))
DIRECTIONAL_CURVE = ("gold", *(f"dir-q{q}" for q in DOSES))
DECISIVE = ("FIRST", "SECOND")


def run_dir(condition: str, seed: int) -> Path:
    if condition == "gold":
        return Path(f"runs/e1/gold__s{seed}")
    return Path(f"runs/e2/{condition}__s{seed}")


def nominal_label_b_pos(condition: str) -> float:
    """Training-label B_pos by construction (§9.4), used if train_config.json lacks it."""
    if condition.startswith("dir-q"):
        return int(condition.removeprefix("dir-q")) / 100
    return 0.0


def _ratio(num, den):
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    out = np.full(np.broadcast(num, den).shape, np.nan)
    np.divide(num, den, out=out, where=den != 0)
    return out


def contributions(t: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per-pair numerators and denominators whose sums reproduce metrics.metrics_from_pairs for
    B_pos, F_flip and A. Sums over resampled clusters then give each bootstrap replicate."""
    h, v_xy, v_yx, c_xy, c_yx = (t[k].to_numpy() for k in ("h", "v_xy", "v_yx", "c_xy", "c_yx"))
    valid = (v_xy != "INVALID") & (v_yx != "INVALID")
    dec = h != "TIE"
    both_dec = valid & np.isin(v_xy, DECISIVE) & np.isin(v_yx, DECISIVE)
    first = (v_xy == "FIRST").astype(float) + (v_yx == "FIRST")
    second = (v_xy == "SECOND").astype(float) + (v_yx == "SECOND")
    return {
        "B_pos": (valid * (first - second), 2.0 * valid),
        "F_flip": ((both_dec & (c_xy != c_yx)).astype(float), both_dec.astype(float)),
        "A": (((c_xy == h) & dec).astype(float) + ((c_yx == h) & dec), 2.0 * dec),
    }


def load(split: str, allow_missing: bool = False) -> tuple[dict, dict]:
    """(condition, seed) -> pair table, and (condition, seed) -> train_config (or {})."""
    tables, configs, missing = {}, {}, []
    for condition in CONDITIONS:
        for seed in SEEDS:
            folder = run_dir(condition, seed)
            path = folder / "eval" / split / "presentations.parquet"
            if not path.exists():
                missing.append(str(path))
                continue
            tables[condition, seed] = metrics.pair_table(pd.read_parquet(path), "greedy_slot")
            cfg_path = folder / "train_config.json"
            configs[condition, seed] = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    if missing and not allow_missing:
        raise SystemExit(f"{len(missing)} runs missing: {missing} (pass --allow-missing for a partial table)")
    if missing:
        warnings.warn(f"{len(missing)} runs missing, skipped: {missing}", stacklevel=2)
    if not tables:
        raise SystemExit(f"no E2 or E1-gold runs found for split {split!r}")
    for key in ("grad_scaling", "micro_batch", "lr", "steps", "effective_batch"):
        values = {cfg.get(key) for cfg in configs.values()}
        if len(values) > 1:
            raise SystemExit(f"runs differ in {key}: {sorted(values, key=str)}; E2 must match E1 Gold")
    return tables, configs


def paired_bootstrap(tables: dict, n_boot: int, seed: int) -> tuple[dict, dict]:
    """Point values and n_boot replicate values per ((condition, seed), metric), all runs using
    the same resampled prompt clusters in each replicate (§12.2)."""
    keys = list(tables)
    ref_ids = np.sort(tables[keys[0]]["pair_id"].to_numpy())
    for key, t in tables.items():
        if len(t) != len(ref_ids) or set(t["pair_id"]) != set(ref_ids):
            raise ValueError(f"{key} does not share the reference pair set; cannot pair runs")
    aligned = {k: t.set_index("pair_id").loc[ref_ids].reset_index() for k, t in tables.items()}
    codes, clusters = pd.factorize(aligned[keys[0]]["prompt_id"])
    n_c = len(clusters)

    rng = np.random.default_rng(seed)
    weights = np.empty((n_boot, n_c), dtype=np.float32)  # times each cluster is drawn
    for b in range(n_boot):
        weights[b] = np.bincount(rng.integers(n_c, size=n_c), minlength=n_c)

    point, reps = {}, {}
    for key, t in aligned.items():
        reference = metrics.metrics_from_pairs(t)
        for metric, (num, den) in contributions(t).items():
            value = float(_ratio(num.sum(), den.sum()))
            want = reference[metric]
            if not (math.isclose(value, want, abs_tol=1e-12) or (math.isnan(value) and math.isnan(want))):
                raise AssertionError(f"{key} {metric}: {value} != metrics.py {want}")
            num_c = np.bincount(codes, weights=num, minlength=n_c).astype(np.float32)
            den_c = np.bincount(codes, weights=den, minlength=n_c).astype(np.float32)
            point[key, metric] = value
            reps[key, metric] = _ratio(weights @ num_c, weights @ den_c)
    return point, reps


def _ci(reps: np.ndarray, level: float = 0.95) -> list[float]:
    lo, hi = np.nanquantile(reps, [(1 - level) / 2, 1 - (1 - level) / 2])
    return [float(lo), float(hi)]


def _sd(values: list[float]) -> float:
    return float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")


def summarize(tables, configs, point, reps) -> tuple[dict, dict]:
    rows, rep_means = {}, {}
    for condition in CONDITIONS:
        seeds = [s for s in SEEDS if (condition, s) in tables]
        if not seeds:
            continue
        labels = [configs[condition, s].get("label_B_pos") for s in seeds]
        from_config = all(v is not None for v in labels)
        row = {
            "seeds": seeds,
            "label_B_pos": float(np.mean(labels)) if from_config else nominal_label_b_pos(condition),
            "label_B_pos_source": "train_config" if from_config else "nominal",
        }
        rep_means[condition] = {}
        for metric in TRACKED:
            values = [point[(condition, s), metric] for s in seeds]
            rep_mean = np.mean([reps[(condition, s), metric] for s in seeds], axis=0)
            rep_means[condition][metric] = rep_mean
            row[metric] = float(np.mean(values))
            row[f"{metric}_seed_sd"] = _sd(values)
            row[f"{metric}_ci95"] = _ci(rep_mean)
            row[f"{metric}_per_seed"] = {f"s{s}": v for s, v in zip(seeds, values, strict=True)}
        rows[condition] = row
    return rows, rep_means


def _seed_t_ci(values: list[float]) -> list[float]:
    """Mean +/- t(n-1) * SD / sqrt(n) over per-seed effects (seed noise only)."""
    n = len(values)
    if n < 2 or n - 1 not in T975:
        return [float("nan"), float("nan")]
    half = T975[n - 1] * _sd(values) / math.sqrt(n)
    return [float(np.mean(values) - half), float(np.mean(values) + half)]


def effects(rows, rep_means, point) -> dict:
    out: dict = {"E_pos": {}}
    for q in DOSES:
        d, n = f"dir-q{q}", f"noise-q{q}"
        if d not in rows or n not in rows:
            continue
        shared = [s for s in rows[d]["seeds"] if s in rows[n]["seeds"]]
        per_seed = {f"s{s}": point[(d, s), "B_pos"] - point[(n, s), "B_pos"] for s in shared}
        out["E_pos"][f"q{q}"] = {
            "value": rows[d]["B_pos"] - rows[n]["B_pos"],
            "ci95": _ci(rep_means[d]["B_pos"] - rep_means[n]["B_pos"]),
            "per_seed": per_seed,
            "seed_sd": _sd(list(per_seed.values())),
            "seed_t_ci95": _seed_t_ci(list(per_seed.values())),
        }

    present = [c for c in CONDITIONS if c in rows]
    if len(present) >= 3:
        x = np.array([rows[c]["label_B_pos"] for c in present])
        y = np.array([rows[c]["B_pos"] for c in present])
        y_reps = np.stack([rep_means[c]["B_pos"] for c in present])  # (conditions, n_boot)
        xc = x - x.mean()
        slope_reps = (xc[:, None] * (y_reps - y_reps.mean(axis=0))).sum(axis=0) / (xc**2).sum()
        rank_x, rank_y = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
        out["slope"] = {
            "conditions": present,
            "value": float((xc * (y - y.mean())).sum() / (xc**2).sum()),
            "ci95": _ci(slope_reps),
            "spearman_rho": float(np.corrcoef(rank_x, rank_y)[0, 1]),
        }
    if all(c in rows for c in DIRECTIONAL_CURVE):
        curve = [rows[c]["B_pos"] for c in DIRECTIONAL_CURVE]
        out["monotonic_directional"] = bool(np.all(np.diff(curve) > 0))
        out["nondecreasing_directional"] = bool(np.all(np.diff(curve) >= 0))
    return out


def _fmt_ci(row: dict, metric: str, signed: bool = False) -> str:
    f = "{:+.3f}" if signed else "{:.3f}"
    lo, hi = row[f"{metric}_ci95"]
    sd = row[f"{metric}_seed_sd"]
    sd_txt = "" if math.isnan(sd) else f" (SD {sd:.3f})"
    return f"{f.format(row[metric])} [{f.format(lo)}, {f.format(hi)}]{sd_txt}"


def print_report(split: str, rows: dict, eff: dict) -> None:
    print(f"\nE2 on {split} (seed means; 95% paired-bootstrap CI; SD across seeds)\n")
    print("| Condition | seeds | label B_pos | B_pos | F_flip | A |")
    print("|---|---|---:|---:|---:|---:|")
    for c, r in rows.items():
        print(
            f"| {c} | {len(r['seeds'])} | {r['label_B_pos']:+.3f} | {_fmt_ci(r, 'B_pos', True)} "
            f"| {_fmt_ci(r, 'F_flip')} | {_fmt_ci(r, 'A')} |"
        )
    if eff["E_pos"]:
        print("\n| q | E_pos = B_pos(dir) - B_pos(noise) | 95% bootstrap CI | seed t 95% CI | per seed |")
        print("|---|---:|---|---|---|")
        for q, e in eff["E_pos"].items():
            seeds = " ".join(f"{s} {v:+.3f}" for s, v in e["per_seed"].items())
            lo, hi = e["seed_t_ci95"]
            print(f"| {q} | {e['value']:+.3f} | [{e['ci95'][0]:+.3f}, {e['ci95'][1]:+.3f}] "
                  f"| [{lo:+.3f}, {hi:+.3f}] | {seeds} |")
    if "slope" in eff:
        s = eff["slope"]
        print(
            f"\nSlope of student B_pos on label B_pos: {s['value']:+.3f} "
            f"[{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}], Spearman rho {s['spearman_rho']:+.3f} "
            f"({len(s['conditions'])} conditions)"
        )
    if "monotonic_directional" in eff:
        print(f"Directional curve strictly increasing: {eff['monotonic_directional']}; "
              f"non-decreasing: {eff['nondecreasing_directional']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "ood"])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-missing", action="store_true", help="build a partial table from the runs present")
    args = ap.parse_args()

    tables, configs = load(args.split, args.allow_missing)
    point, reps = paired_bootstrap(tables, args.n_boot, args.seed)
    rows, rep_means = summarize(tables, configs, point, reps)
    eff = effects(rows, rep_means, point)

    per_run = {f"{c}__s{s}": metrics.metrics_from_pairs(t) for (c, s), t in tables.items()}
    result = {
        "split": args.split,
        "n_boot": args.n_boot,
        "n_pairs": int(len(next(iter(tables.values())))),
        "conditions": rows,
        **eff,
        "runs": per_run,
    }
    Path("reports").mkdir(exist_ok=True)
    out = Path(f"reports/e2_{args.split}.json")
    out.write_text(json.dumps(result, indent=2))
    print_report(args.split, rows, eff)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
