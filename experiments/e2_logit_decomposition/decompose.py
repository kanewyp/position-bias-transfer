"""Fix 1: verdict log-odds decomposition for E1 and E2 (exploratory secondary analysis, added after
seeing the E2 results; docs/decisions.md 2026-11-28). Primary results stay B_pos / E_pos.

For every run, posbias.metrics.logit_table splits m = lp_a - lp_b of each pair into a position
component (preference for the first slot, in logits) and a content component (preference for
response x); logit_decomposition summarises them as position_shift, content_sd, std_shift
(= position_shift / content_sd, for comparing models whose logit scales differ, e.g. teacher vs
student) and content_auc.
Greedy B_pos is read from each run's metrics.json for side-by-side comparison.

Statistics as in collect_e2.py: a condition's value is its seed mean; 95% CIs come from a paired,
prompt-clustered bootstrap (same resampled prompts for every run; test-sample noise only); the
seed SD and per-seed values are reported next to them. E2 effects use same-seed differences
(dir s_i and noise s_i share their treated pairs and training seed).

Usage (CPU, a few minutes):
  uv run python experiments/e2_logit_decomposition/decompose.py --split test
  uv run python experiments/e2_logit_decomposition/decompose.py --split ood
  add --allow-missing to build a partial table when some runs are not downloaded
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from posbias import metrics

E2_DOSES = (25, 50, 75, 100)
E2_SEEDS = (0, 1, 2, 3, 4, 5)
CONDITIONS = {  # condition: (runs root, run-name prefix, seeds)
    "teacher": ("runs/e1", "teacher", (0,)),
    "base": ("runs/e1", "base", (0,)),
    "text": ("runs/e1", "text", (0, 1, 2)),
    "gold": ("runs/e1", "gold", (0, 1, 2, 3, 4, 5)),  # also E2 q = 0
    **{f"{m}-q{q}": ("runs/e2", f"{m}-q{q}", E2_SEEDS) for m in ("dir", "noise") for q in E2_DOSES},
}
SUMMARIES = ("position_shift", "content_sd", "std_shift", "content_auc")
CHUNK = 250  # bootstrap replicates per batch (memory)


def load(split: str, allow_missing: bool) -> tuple[dict, list[str]]:
    tables, missing = {}, []
    for cond, (root, prefix, seeds) in CONDITIONS.items():
        for s in seeds:
            run = Path(root) / f"{prefix}__s{s}" / "eval" / split
            if not (run / "presentations.parquet").exists():
                missing.append(str(run))
                continue
            t = metrics.logit_table(pd.read_parquet(run / "presentations.parquet"))
            b_pos = json.loads((run / "metrics.json").read_text())["greedy"]["B_pos"]
            tables[cond, s] = (t.sort_values("pair_id").reset_index(drop=True), b_pos)
    if missing and not allow_missing:
        raise SystemExit("missing runs (use --allow-missing for a partial table):\n" + "\n".join(missing))
    return tables, missing


def per_run(tables: dict, n_boot: int, seed: int) -> tuple[dict, dict]:
    """Point values and bootstrap replicates per (condition, seed), every run using the same
    resampled prompt clusters in each replicate."""
    ref = next(iter(tables.values()))[0]
    for key, (t, _) in tables.items():
        if not t["pair_id"].equals(ref["pair_id"]):
            raise ValueError(f"{key} does not share the reference pair set; cannot pair runs")
    codes, clusters = pd.factorize(ref["prompt_id"])
    rng = np.random.default_rng(seed)
    draws = np.stack([np.bincount(rng.integers(len(clusters), size=len(clusters)),
                                  minlength=len(clusters)) for _ in range(n_boot)])
    point, reps = {}, {}
    for key, (t, b_pos) in tables.items():
        point[key] = {**metrics.logit_decomposition(t), "B_pos": b_pos}
        parts = [metrics.logit_decomposition(t, draws[i:i + CHUNK][:, codes])
                 for i in range(0, n_boot, CHUNK)]
        reps[key] = {k: np.concatenate([p[k] for p in parts]) for k in SUMMARIES}
    return point, reps


def _ci(x: np.ndarray) -> list[float]:
    return [round(float(v), 4) for v in np.nanquantile(x, [0.025, 0.975])]


def summarize(point: dict, reps: dict) -> dict:
    rows = {}
    for cond in CONDITIONS:
        seeds = [s for c, s in point if c == cond]
        if not seeds:
            continue
        row = {"seeds": seeds}
        for k in (*SUMMARIES, "B_pos"):
            vals = [point[cond, s][k] for s in seeds]
            row[k] = {"mean": round(float(np.mean(vals)), 4),
                      "seed_sd": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else None,
                      "per_seed": [round(v, 4) for v in vals]}
            if k in SUMMARIES:
                row[k]["ci95"] = _ci(np.mean([reps[cond, s][k] for s in seeds], axis=0))
        rows[cond] = row
    return rows


def contrast(point: dict, reps: dict, a: str, b: str, k: str, paired: bool) -> dict | None:
    """Seed mean of a minus seed mean of b. paired: same-seed differences (shared seeds only)."""
    sa, sb = ([s for c, s in point if c == x] for x in (a, b))
    if paired:
        sa = sb = sorted(set(sa) & set(sb))
    if not sa or not sb:
        return None
    pt = np.mean([point[a, s][k] for s in sa]) - np.mean([point[b, s][k] for s in sb])
    rp = np.mean([reps[a, s][k] for s in sa], axis=0) - np.mean([reps[b, s][k] for s in sb], axis=0)
    out = {"diff": round(float(pt), 4), "ci95": _ci(rp), "seeds_a": sa, "seeds_b": sb}
    if paired:
        out["per_seed"] = [round(point[a, s][k] - point[b, s][k], 4) for s in sa]
    return out


def dir_slope(point: dict, reps: dict, doses=(0, 25, 50, 75)) -> dict | None:
    """OLS slope of the dir seed-mean position shift on q over q <= 0.75 (q = 1 excluded: its labels
    are perfectly fit, training loss -> 0, so logits are unbounded). Logits per unit q."""
    conds = ["gold" if q == 0 else f"dir-q{q}" for q in doses]
    seeds = {c: [s for cc, s in point if cc == c] for c in conds}
    if any(not v for v in seeds.values()):
        return None
    x = np.array(doses) / 100
    y = np.array([np.mean([point[c, s]["position_shift"] for s in seeds[c]]) for c in conds])
    yr = np.stack([np.mean([reps[c, s]["position_shift"] for s in seeds[c]], axis=0) for c in conds])
    xc = x - x.mean()
    fit = lambda v: float(xc @ (v - v.mean()) / (xc @ xc))  # noqa: E731
    return {"slope": round(fit(y), 4), "ci95": _ci(np.array([fit(yr[:, b]) for b in range(yr.shape[1])])),
            "doses": list(doses), "seed_means": [round(float(v), 4) for v in y]}


def effects(point: dict, reps: dict) -> dict:
    eff = {"e1_text_minus_gold": {k: contrast(point, reps, "text", "gold", k, False) for k in SUMMARIES},
           "e1_text_minus_teacher": {k: contrast(point, reps, "text", "teacher", k, False) for k in SUMMARIES},
           "e2_dir_slope_q0_to_q75": dir_slope(point, reps)}
    for q in E2_DOSES:
        eff[f"e2_dir_minus_noise_q{q}"] = {
            k: contrast(point, reps, f"dir-q{q}", f"noise-q{q}", k, True) for k in SUMMARIES}
    return eff


def print_table(split: str, rows: dict, eff: dict) -> None:
    print(f"\nLogit decomposition on {split} (seed means; 95% CI = test noise only; SD across seeds)\n")
    print("| Condition | seeds | B_pos | position shift [95% CI] (SD) | content SD | std shift | content AUC [95% CI] |")
    print("|---|---:|---:|---|---:|---:|---|")
    for cond, r in rows.items():
        ps, ca = r["position_shift"], r["content_auc"]
        sd = f" ({ps['seed_sd']:.2f})" if ps["seed_sd"] is not None else ""
        print(f"| {cond} | {len(r['seeds'])} | {r['B_pos']['mean']:+.3f} | {ps['mean']:+.2f} "
              f"[{ps['ci95'][0]:+.2f}, {ps['ci95'][1]:+.2f}]{sd} | {r['content_sd']['mean']:.2f} | "
              f"{r['std_shift']['mean']:+.2f} | "
              f"{ca['mean']:.3f} [{ca['ci95'][0]:.3f}, {ca['ci95'][1]:.3f}] |")
    print("\nE2 dir - noise (same-seed differences):")
    for q in E2_DOSES:
        e = eff[f"e2_dir_minus_noise_q{q}"]
        if e["position_shift"]:
            p, a = e["position_shift"], e["content_auc"]
            print(f"  q={q}%: position shift {p['diff']:+.2f} {p['ci95']} | content AUC {a['diff']:+.3f} "
                  f"{a['ci95']} | seeds {p['seeds_a']}")
    if eff["e2_dir_slope_q0_to_q75"]:
        s = eff["e2_dir_slope_q0_to_q75"]
        print(f"  dir position-shift slope, q = 0..0.75: {s['slope']:+.2f} logits per unit q {s['ci95']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "ood"])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-missing", action="store_true", help="build a partial table from the runs present")
    args = ap.parse_args()
    tables, missing = load(args.split, args.allow_missing)
    point, reps = per_run(tables, args.n_boot, args.seed)
    rows, eff = summarize(point, reps), effects(point, reps)
    print_table(args.split, rows, eff)
    out = Path("reports") / f"logit_decomposition_{args.split}.json"
    out.write_text(json.dumps({"split": args.split, "n_boot": args.n_boot, "bootstrap_seed": args.seed,
                               "missing_runs": missing, "conditions": rows, "effects": eff}, indent=2))
    print(f"\nwrote {out}" + (f" ({len(missing)} runs missing)" if missing else ""))


if __name__ == "__main__":
    main()
