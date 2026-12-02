"""Read-outs for the final additions (docs/decisions.md 2026-12-02). CPU only, saved runs only.

  1. Inference-time baselines, per split:
       Offset   subtract one constant from lp_a - lp_b (its median on that run's VAL split), one pass;
       TwoPass  average the T = 1 restricted probabilities of both orders by response, pick x or y.
                Its B_pos and F_flip are 0 by construction, so only agreement is informative.
  2. Offset on E2 students vs the real teacher bias. E2 has no val split, so every condition in this
     table is cross-fitted on test (fit on half of the prompts, apply to the other half).
  3. E2 directional curve predicted from Gold: with P = sigmoid(Gold's content log-odds), a label is
     FIRST with probability q + (1-q)P (x first) or q + (1-q)(1-P) (y first). Nothing is fitted to E2.
  4. E3 format x averaging design (Text, Soft-T1, SwapAvg-hard, SwapAvg-soft) and SwapFilter: paired
     prompt-clustered bootstrap plus the matched-agreement rule (writeup/METRICS.md section 8).

Conditions whose runs are absent are listed as missing and skipped, so this works before and after
the GPU runs. Writes reports/final_runs.{json,md}.

  uv run python experiments/kw-final-runs/analyze.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from posbias import metrics
from posbias.core import Content, Slot, to_content, to_slot

LP = ["lp_a", "lp_b", "lp_c"]  # FIRST, SECOND, TIE
SLOTS = np.array([str(Slot.FIRST), str(Slot.SECOND), str(Slot.TIE)])
ROOT = {"base": "e1", "gold": "e1", "text": "e1", "teacher": "e1"}
N_SEEDS = {"base": 1, "teacher": 1, "gold": 6}  # dir-q*: 6, every other recipe: 3
BASELINES = ("gold", "text", "soft-t1", "soft-t4", "rand-swapsize", "strat-within-swapsize",
             "swapfilter", "swapavg-hard", "swapavg-soft", "teacher")
DOSES = (12.5, 25, 37.5, 50, 75)  # q = 100% labels are fit perfectly: no finite logit prediction
DESIGN = ("text", "soft-t1", "swapavg-hard", "swapavg-soft", "swapfilter")
CONTRASTS = (  # (treated, reference, question)
    ("swapavg-soft", "soft-t1", "averaging, soft labels (primary)"),
    ("swapavg-hard", "text", "averaging, hard labels (primary)"),
    ("soft-t1", "text", "format, not averaged"),
    ("swapavg-soft", "swapavg-hard", "format, averaged"),
    ("swapavg-hard", "swapfilter", "relabel vs drop"),
    ("swapavg-soft", "swapfilter", "soft average vs drop"),
    ("swapavg-soft", "teacher", "vs the single-pass teacher"),
    ("swapavg-hard", "teacher", "vs the single-pass teacher"),
)
KEYS = ("B_pos", "F_flip", "A_half")


def load(condition: str, split: str) -> list[pd.DataFrame]:
    """Every expected seed's presentations, or [] if any is missing (no partial seed means)."""
    root = ROOT.get(condition, "e2" if condition.startswith("dir-") else "e3")
    n = N_SEEDS.get(condition, 6 if condition.startswith("dir-") else 3)
    paths = [Path(f"runs/{root}/{condition}__s{s}/eval/{split}/presentations.parquet") for s in range(n)]
    if not all(p.exists() for p in paths):
        return []
    return [pd.read_parquet(p).sort_values(["pair_id", "order"]).reset_index(drop=True) for p in paths]


def margin(pres: pd.DataFrame) -> np.ndarray:
    return (pres["lp_a"] - pres["lp_b"]).to_numpy(float)


def with_offset(pres: pd.DataFrame, b: float) -> pd.DataFrame:
    """Verdicts after shifting lp_a - lp_b by -b (restricted argmax over A/B/C)."""
    z = pres[LP].to_numpy(float) + np.array([-b / 2, b / 2, 0.0])
    return pres.assign(v=SLOTS[z.argmax(axis=1)])


def crossfit_offset(pres: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    prompts = np.sort(pres["prompt_id"].unique())
    half = np.random.default_rng(seed).permutation(prompts)[: len(prompts) // 2]
    k = pres["prompt_id"].isin(half).to_numpy()
    m = margin(pres)
    return pd.concat([with_offset(pres[k], np.median(m[~k])), with_offset(pres[~k], np.median(m[k]))])


def two_pass(pres: pd.DataFrame) -> pd.DataFrame:
    """Both orders' probabilities averaged by response, forced to x or y, as slot verdicts."""
    z = pres[LP].to_numpy(float)
    p = np.exp(z - z.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    first_is_x = np.array([to_content(Slot.FIRST, o) == Content.X for o in pres["order"]])
    diff = np.where(first_is_x, p[:, 0] - p[:, 1], p[:, 1] - p[:, 0])  # p(x) - p(y)
    total = pd.Series(diff, index=pres.index).groupby(pres["pair_id"]).transform("sum")
    pick = np.where(total >= 0, str(Content.X), str(Content.Y))
    return pres.assign(v=[str(to_slot(c, o)) for c, o in zip(pick, pres["order"], strict=True)])


def mean_metrics(tables: list[pd.DataFrame], col: str = "v") -> dict[str, float]:
    rows = [metrics.compute_metrics(t, col) for t in tables]
    return {k: float(np.mean([r[k] for r in rows])) for k in KEYS}


def baselines(split: str) -> dict:
    out = {}
    for c in BASELINES:
        runs, val = load(c, split), load(c, "val")
        if not runs or not val:
            continue
        out[c] = {
            "single_pass": mean_metrics(runs, "greedy_slot"),
            "offset_fit_on_val": mean_metrics(
                [with_offset(r, np.median(margin(v))) for r, v in zip(runs, val, strict=True)]),
            "two_pass": mean_metrics([two_pass(r) for r in runs]),
        }
    return out


def offset_e2() -> dict:
    out = {}
    for c in ("gold", *(f"dir-q{q:g}" for q in DOSES), "text", "teacher", "swapfilter"):
        runs = load(c, "test")
        if runs:
            out[c] = {"single_pass": mean_metrics(runs, "greedy_slot"),
                      "offset_crossfit": mean_metrics([crossfit_offset(r) for r in runs])}
    return out


def predicted_dir(content: np.ndarray, q: float) -> dict[str, float]:
    """B_pos and mean position log-odds predicted for dir-q from Gold's content log-odds."""
    p = 1 / (1 + np.exp(-content))
    a, b = q + (1 - q) * p, q + (1 - q) * (1 - p)
    m_xy, m_yx = np.log(a / (1 - a)), np.log(b / (1 - b))
    return {"B_pos": float((np.sign(m_xy) + np.sign(m_yx)).mean() / 2),
            "position": float(((m_xy + m_yx) / 2).mean())}


def prediction(split: str) -> dict:
    gold = [metrics.logit_table(t)["content"].to_numpy() for t in load("gold", split)]
    out = {}
    for q in DOSES:
        pred = [predicted_dir(c, q / 100) for c in gold]
        row = {f"pred_{k}": float(np.mean([p[k] for p in pred])) for k in ("B_pos", "position")}
        runs = load(f"dir-q{q:g}", split)
        if runs:
            b = [metrics.compute_metrics(t, "greedy_slot")["B_pos"] for t in runs]
            s = [metrics.logit_table(t)["position"].mean() for t in runs]
            row |= {"obs_B_pos": float(np.mean(b)), "obs_B_pos_seed_sd": float(np.std(b, ddof=1)),
                    "obs_position": float(np.mean(s)), "obs_position_seed_sd": float(np.std(s, ddof=1))}
        out[f"{q:g}"] = row
    return out


def parts(t: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per-pair numerators/denominators that sum to the metrics.py value (asserted in design)."""
    h, vx, vy, cx, cy = (t[k].to_numpy() for k in ("h", "v_xy", "v_yx", "c_xy", "c_yx"))
    dec, valid = h != "TIE", (vx != "INVALID") & (vy != "INVALID")
    both = np.isin(vx, metrics.DECISIVE) & np.isin(vy, metrics.DECISIVE)
    half = sum((c == h) + 0.5 * (v == "TIE") for c, v in ((cx, vx), (cy, vy))) * dec
    net = sum((v == "FIRST").astype(float) - (v == "SECOND") for v in (vx, vy)) * valid
    return {"B_pos": (net, 2.0 * valid), "F_flip": (both * (cx != cy) * 1.0, both * 1.0),
            "A_half": (half, 2.0 * dec), "decisive_pair_coverage": (both * 1.0, np.ones(len(t)))}


def design(split: str, n_boot: int) -> dict:
    """Seed-mean metrics, and paired contrasts with prompt-clustered bootstrap intervals."""
    runs = {c: load(c, split) for c in (*DESIGN, "teacher")}
    tables = {c: [metrics.pair_table(r) for r in rs] for c, rs in runs.items() if rs}
    ref = tables["teacher"][0]
    codes, prompts = pd.factorize(ref["prompt_id"])
    rng = np.random.default_rng(0)
    w = np.stack([np.bincount(rng.integers(len(prompts), size=len(prompts)), minlength=len(prompts))
                  for _ in range(n_boot)]).astype(float)
    point, reps = {}, {}
    for c, ts in tables.items():
        pts, rps = [], []
        for t in ts:
            if not t["pair_id"].equals(ref["pair_id"]):
                raise ValueError(f"{c} {split}: pairs differ from the teacher's")
            want, p, r = metrics.metrics_from_pairs(t), {}, {}
            for k, (num, den) in parts(t).items():
                p[k] = num.sum() / den.sum()
                assert np.isclose(p[k], want[k]), (c, k, p[k], want[k])
                r[k] = (w @ np.bincount(codes, num, len(prompts))) / (w @ np.bincount(codes, den, len(prompts)))
            p["abs_B_pos"], r["abs_B_pos"] = abs(p["B_pos"]), np.abs(r["B_pos"])
            pts.append(p)
            rps.append(r)
        point[c] = {k: np.array([p[k] for p in pts]) for k in pts[0]}
        reps[c] = {k: np.mean([r[k] for r in rps], axis=0) for k in rps[0]}
    out = {"conditions": {c: {k: {"mean": float(v.mean()),
                                  "seed_sd": float(v.std(ddof=1)) if len(v) > 1 else None}
                              for k, v in p.items()} for c, p in point.items()}, "contrasts": []}
    for a, b, question in CONTRASTS:
        if a not in point or b not in point:
            continue
        row = {"treated": a, "reference": b, "question": question}
        for k in ("A_half", "B_pos", "abs_B_pos", "F_flip", "decisive_pair_coverage"):
            d = reps[a][k] - reps[b][k]
            row[k] = {"diff": float(point[a][k].mean() - point[b][k].mean()),
                      "ci95": [float(x) for x in np.quantile(d, [0.025, 0.975])],
                      "ci90": [float(x) for x in np.quantile(d, [0.05, 0.95])]}
        row["agreement"] = metrics.matched_agreement(
            *row["A_half"]["ci90"], row["decisive_pair_coverage"]["diff"])
        out["contrasts"].append(row)
    return out


def markdown(res: dict) -> str:
    f = "{:+.3f}".format
    g = "{:.3f}".format
    ci = lambda x, k="ci95": f"{f(x['diff'])} [{f(x[k][0])}, {f(x[k][1])}]"  # noqa: E731
    out = ["# Final additions: baselines, E2 prediction, SwapAvg", "",
           "Generated by `experiments/kw-final-runs/analyze.py`; do not edit. Offset, TwoPass and the",
           "E2 prediction are post-hoc (exploratory). Values are seed means.", "",
           f"Runs not available yet: {', '.join(res['missing']) or 'none'}.", ""]
    for split in ("test", "ood"):
        out += [f"## Inference-time baselines, {split}", "",
                "| Judge | B_pos | F_flip | A½ | Offset B_pos | Offset F_flip | Offset A½ | TwoPass A½ |",
                "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for c, r in res["baselines"][split].items():
            s, o = r["single_pass"], r["offset_fit_on_val"]
            out.append(f"| {c} | {f(s['B_pos'])} | {g(s['F_flip'])} | {g(s['A_half'])} | {f(o['B_pos'])} "
                       f"| {g(o['F_flip'])} | {g(o['A_half'])} | {g(r['two_pass']['A_half'])} |")
        out += ["", "TwoPass has B_pos = F_flip = 0 by construction and costs two passes per pair.", ""]
    out += ["## Offset: injected bias vs the real teacher's bias (test, cross-fitted by prompt)", "",
            "| Judge | F_flip | after Offset | A½ | after Offset |", "|---|---:|---:|---:|---:|"]
    for c, r in res["offset_e2"].items():
        s, o = r["single_pass"], r["offset_crossfit"]
        out.append(f"| {c} | {g(s['F_flip'])} | {g(o['F_flip'])} | {g(s['A_half'])} | {g(o['A_half'])} |")
    for split in ("test", "ood"):
        out += ["", f"## E2 directional curve predicted from Gold, {split}", "",
                "| q (%) | B_pos predicted | B_pos observed (seed SD) | position predicted | position observed (seed SD) |",
                "|---:|---:|---:|---:|---:|"]
        for q, r in res["prediction"][split].items():
            obs = [f"{f(r[f'obs_{k}'])} ({g(r[f'obs_{k}_seed_sd'])})" if f"obs_{k}" in r else "not run yet"
                   for k in ("B_pos", "position")]
            out.append(f"| {q} | {f(r['pred_B_pos'])} | {obs[0]} | {f(r['pred_position'])} | {obs[1]} |")
    for split in ("val", "test", "ood"):
        d = res["design"][split]
        out += ["", f"## E3 format × averaging, {split}", "",
                "| Condition | B_pos (seed SD) | F_flip | A½ | coverage |", "|---|---:|---:|---:|---:|"]
        for c, r in d["conditions"].items():
            sd = "—" if r["B_pos"]["seed_sd"] is None else g(r["B_pos"]["seed_sd"])
            out.append(f"| {c} | {f(r['B_pos']['mean'])} ({sd}) | {g(r['F_flip']['mean'])} "
                       f"| {g(r['A_half']['mean'])} | {g(r['decisive_pair_coverage']['mean'])} |")
        out += ["", "| Treated − reference | Question | ΔA½ [90% CI] | agreement | Δ\\|B_pos\\| [95% CI] | ΔF_flip [95% CI] |",
                "|---|---|---|---|---|---|"]
        for r in d["contrasts"]:
            out.append(f"| {r['treated']} − {r['reference']} | {r['question']} | {ci(r['A_half'], 'ci90')} "
                       f"| {r['agreement']} | {ci(r['abs_B_pos'])} | {ci(r['F_flip'])} |")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=Path("reports/final_runs"))
    args = ap.parse_args()
    new = ("swapavg-soft", "swapavg-hard", "dir-q12.5", "dir-q37.5")
    res = {
        "missing": [c for c in new if not (load(c, "test") and load(c, "ood"))],
        "baselines": {s: baselines(s) for s in ("test", "ood")},
        "offset_e2": offset_e2(),
        "prediction": {s: prediction(s) for s in ("test", "ood")},
        "design": {s: design(s, args.n_boot) for s in ("val", "test", "ood")},
    }
    args.out.with_suffix(".json").write_text(json.dumps(res, indent=2))
    args.out.with_suffix(".md").write_text(markdown(res))
    print(markdown(res))


if __name__ == "__main__":
    main()
