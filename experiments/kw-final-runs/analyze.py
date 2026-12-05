"""Read-outs for the final additions (docs/decisions.md 2026-12-02). CPU only, saved runs only.

  1. Inference-time baselines, per split:
       Offset   subtract one constant from lp_a - lp_b (its median on that run's VAL split), one pass;
       TwoPass  average the T = 1 restricted probabilities of both orders by response, pick x or y.
                Its B_pos and F_flip are 0 by construction, so only agreement is informative.
  2. Offset on E2 students vs the real teacher bias. E2 has no val split, so every condition in this
     table is cross-fitted on test (fit on half of the prompts, apply to the other half).
  3. E2 directional curve predicted from Gold: with P = sigmoid(Gold's content log-odds), a label is
     FIRST with probability q + (1-q)P (x first) or q + (1-q)(1-P) (y first). Nothing is fitted to E2.
  4. E3 format x averaging design (Text, Soft-T1, SwapAvg-hard, SwapAvg-soft) next to every other E3
     recipe: paired prompt-clustered bootstrap plus the matched-agreement rule (writeup/METRICS.md
     section 8), and a seed-level t interval over same-seed differences.
  5. E2 directional curve over all seven doses (greedy and log-odds view). The frozen H1 analysis
     (collect_e2.py, decompose.py) keeps its four doses and is not touched here.
  6. Diagnostics: exact A/B verdict ties (greedy resolves them to FIRST), B_pos with those ties split
     evenly, and how much the position log-odds vary from pair to pair. Post-hoc, sensitivity only.
  7. E1 in accuracy terms: A_first / A_second (agreement when the human-preferred response is shown
     first / second; A is their mean and, without ties, their gap equals B_pos), and what Text answers
     where the teacher answers TIE. Post-hoc, descriptive.
  8. One row per new run: training settings, label metrics and every evaluation (final_runs_per_run.csv).

Conditions whose runs are absent are listed as missing and skipped, so this works before and after
the GPU runs. Writes reports/final_runs.{json,md} and reports/final_runs_per_run.csv.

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
CURVE = ("gold", *(f"dir-q{q:g}" for q in (*DOSES, 100)))
DESIGN = ("text", "soft-t1", "soft-t4", "rand-swapsize", "strat-within-swapsize", "strat-swapsize",
          "swapfilter", "swapavg-hard", "swapavg-soft")
NEW = {"swapavg-soft": ("e3", 3), "swapavg-hard": ("e3", 3), "dir-q12.5": ("e2", 6), "dir-q37.5": ("e2", 6)}
T975 = {2: 4.303, 5: 2.571}  # t quantile for 3 and 6 seeds
CONTRASTS = (  # (treated, reference, question)
    ("swapavg-soft", "soft-t1", "averaging, soft labels (primary)"),
    ("swapavg-hard", "text", "averaging, hard labels (primary)"),
    ("soft-t1", "text", "format, not averaged"),
    ("soft-t4", "text", "format, not averaged (H2 pair)"),
    ("swapavg-soft", "swapavg-hard", "format, averaged"),
    ("swapavg-hard", "swapfilter", "relabel vs drop"),
    ("swapavg-soft", "swapfilter", "soft average vs drop"),
    ("swapavg-soft", "teacher", "vs the single-pass teacher"),
    ("swapavg-hard", "teacher", "vs the single-pass teacher"),
)
KEYS = ("B_pos", "F_flip", "A_half")


def seed_t_ci(v: np.ndarray) -> list[float]:
    """Mean +/- t * SD / sqrt(n) over per-seed values: seed noise only."""
    v = np.asarray(v, float)
    half = T975[len(v) - 1] * v.std(ddof=1) / np.sqrt(len(v))
    return [float(v.mean() - half), float(v.mean() + half)]


def load(condition: str, split: str) -> list[pd.DataFrame]:
    """Every expected seed's presentations, or [] if any is missing (no partial seed means)."""
    root = ROOT.get(condition, "e2" if condition.startswith(("dir-", "noise-")) else "e3")
    n = N_SEEDS.get(condition, 6 if condition.startswith(("dir-", "noise-")) else 3)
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
            "position": float(((m_xy + m_yx) / 2).mean()),
            "content_sd": float(((m_xy - m_yx) / 2).std())}


def prediction(split: str) -> dict:
    gold = [metrics.logit_table(t)["content"].to_numpy() for t in load("gold", split)]
    out = {}
    for q in DOSES:
        pred = [predicted_dir(c, q / 100) for c in gold]
        row = {f"pred_{k}": float(np.mean([p[k] for p in pred])) for k in ("B_pos", "position", "content_sd")}
        runs = load(f"dir-q{q:g}", split)
        if runs:
            b = [metrics.compute_metrics(t, "greedy_slot")["B_pos"] for t in runs]
            s = [metrics.logit_table(t)["position"].mean() for t in runs]
            row |= {"obs_B_pos": float(np.mean(b)), "obs_B_pos_seed_sd": float(np.std(b, ddof=1)),
                    "obs_position": float(np.mean(s)), "obs_position_seed_sd": float(np.std(s, ddof=1))}
        out[f"{q:g}"] = row
    return out


def curve(split: str) -> dict:
    """Seed means for every directional dose: greedy metrics and the log-odds decomposition."""
    out = {}
    for c in CURVE:
        runs = load(c, split)
        if not runs:
            continue
        rows = []
        for t in runs:
            d = metrics.logit_decomposition(metrics.logit_table(t))
            rows.append({k: v for k, v in metrics.compute_metrics(t, "greedy_slot").items()
                         if k in ("B_pos", "F_flip", "A", "A_half")}
                        | {k: float(np.squeeze(d[k])) for k in ("position_shift", "content_sd", "content_auc")})
        df = pd.DataFrame(rows)
        out[c] = {k: {"mean": float(df[k].mean()), "seed_sd": float(df[k].std(ddof=1)),
                      "seed_t_ci95": seed_t_ci(df[k])} for k in df}
    return out


def diagnostics(split: str) -> dict:
    """Exact-tie share, B_pos with those ties counted as 0, and the across-pair SD of position log-odds."""
    out = {}
    for c in ("base", *CURVE, *(f"noise-q{q}" for q in (25, 50, 75, 100)), *DESIGN, "teacher"):
        rows = []
        for t in load(c, split):
            v = t["greedy_slot"].astype(str)
            tie = (t["lp_a"] == t["lp_b"]) & v.isin(metrics.DECISIVE)
            b = metrics.compute_metrics(t, "greedy_slot")["B_pos"]
            b_split = metrics.compute_metrics(t.assign(v=v.where(~tie, str(Slot.TIE))), "v")["B_pos"]
            pos = metrics.logit_table(t)["position"]
            rows.append((tie.mean(), b, b_split, pos.mean(), pos.std()))
        if rows:
            m = np.mean(rows, axis=0)
            out[c] = dict(zip(("exact_tie_share", "B_pos", "B_pos_ties_split", "position", "position_sd_across_pairs"),
                              map(float, m), strict=True))
            if len(rows) > 1:
                out[c]["B_pos_ties_split_seed_t_ci95"] = seed_t_ci(np.array(rows)[:, 2])
    return out


def e1_order(split: str, n_boot: int) -> dict:
    """E1 judges: seed-mean A, A_first, A_second, B_pos, seed SD and a prompt-clustered bootstrap CI."""
    out = {}
    for c in ("base", "gold", "text", "teacher"):
        tables = [metrics.pair_table(t) for t in load(c, split)]
        codes, prompts = pd.factorize(tables[0]["prompt_id"])
        rng = np.random.default_rng(0)
        w = np.stack([np.bincount(rng.integers(len(prompts), size=len(prompts)), minlength=len(prompts))
                      for _ in range(n_boot)]).astype(float)
        row = {}
        for k in ("A_first", "A_second"):
            pts, reps = [], []
            for t in tables:
                num, den = parts(t)[k]
                pts.append(num.sum() / den.sum())
                reps.append((w @ np.bincount(codes, num, len(prompts))) / (w @ np.bincount(codes, den, len(prompts))))
            row[k] = {"mean": float(np.mean(pts)), "per_seed": [float(x) for x in pts],
                      "ci95": [float(x) for x in np.quantile(np.mean(reps, axis=0), [0.025, 0.975])]}
        for k in ("A", "B_pos"):
            row[k] = {"mean": float(np.mean([metrics.metrics_from_pairs(t)[k] for t in tables]))}
        out[c] = row
    return out


def text_where_teacher_ties(split: str) -> dict:
    """Share of Text's verdicts (FIRST / SECOND / TIE) on the presentations where the teacher says TIE."""
    teacher = load("teacher", split)[0]
    tie = (teacher["greedy_slot"] == str(Slot.TIE)).to_numpy()
    rows = [t.loc[tie, "greedy_slot"].value_counts(normalize=True) for t in load("text", split)]
    return {"n_teacher_tie_presentations": int(tie.sum()),
            **{v: [float(r.get(v, 0.0)) for r in rows] for v in ("FIRST", "SECOND", "TIE")}}


def new_runs() -> pd.DataFrame:
    """One row per new run and split: provenance, training settings, label metrics, greedy metrics."""
    rows = []
    for c, (root, n) in NEW.items():
        for s in range(n):
            d = Path(f"runs/{root}/{c}__s{s}")
            for split in ("val", "test", "ood") if root == "e3" else ("test", "ood"):
                if not (d / "eval" / split / "metrics.json").exists():
                    continue
                cfg = json.loads((d / "train_config.json").read_text())
                ev = json.loads((d / "eval" / split / "config.json").read_text())
                steps = [json.loads(x)["step"] for x in (d / "train_log.jsonl").read_text().splitlines()]
                m = metrics.compute_metrics(
                    pd.read_parquet(d / "eval" / split / "presentations.parquet"), "greedy_slot")
                rows.append({"run": d.name, "split": split, "git_sha": cfg["git_sha"][:7],
                             "steps_logged": max(steps), "lr": cfg["lr"], "n_train_pairs": cfg["n_pairs"],
                             "train_hours": round(cfg["seconds"] / 3600, 2),
                             "label_B_pos": cfg["label_B_pos"], "label_A": cfg["label_A"],
                             "fallback_rate": ev["fallback_rate"], "n_pairs": int(m["n_pairs"]),
                             **{k: round(m[k], 5) for k in ("B_pos", "F_flip", "A", "A_half",
                                                           "decisive_pair_coverage", "invalid_rate")}})
    return pd.DataFrame(rows)


def label_metrics() -> dict:
    """Metrics of the training labels themselves (argmax verdict), from each recipe's train_config.json."""
    out = {}
    for c in DESIGN:
        p = Path(f"runs/{ROOT.get(c, 'e3')}/{c}__s0/train_config.json")
        if p.exists():
            cfg = json.loads(p.read_text())
            out[c] = {k: cfg[k] for k in ("n_pairs", "label_B_pos", "label_A")}
    return out


def parts(t: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per-pair numerators/denominators that sum to the metrics.py value (asserted in design)."""
    h, vx, vy, cx, cy = (t[k].to_numpy() for k in ("h", "v_xy", "v_yx", "c_xy", "c_yx"))
    dec, valid = h != "TIE", (vx != "INVALID") & (vy != "INVALID")
    both = np.isin(vx, metrics.DECISIVE) & np.isin(vy, metrics.DECISIVE)
    right = sum((c == h) * 1.0 for c in (cx, cy)) * dec
    half = right + sum(0.5 * (v == "TIE") for v in (vx, vy)) * dec
    net = sum((v == "FIRST").astype(float) - (v == "SECOND") for v in (vx, vy)) * valid
    first = np.where(h == "X", cx == h, cy == h) * dec * 1.0
    second = np.where(h == "X", cy == h, cx == h) * dec * 1.0
    return {"A_first": (first, dec * 1.0), "A_second": (second, dec * 1.0),
            "B_pos": (net, 2.0 * valid), "F_flip": (both * (cx != cy) * 1.0, both * 1.0),
            "A": (right, 2.0 * dec), "A_half": (half, 2.0 * dec), "decisive_pair_coverage": (both * 1.0, np.ones(len(t)))}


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
            if len(point[a][k]) == len(point[b][k]):  # same seeds, paired (not for the one-run teacher)
                d_seed = point[a][k] - point[b][k]
                row[k] |= {"per_seed": [float(x) for x in d_seed], "seed_t_ci95": seed_t_ci(d_seed)}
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
                "| q (%) | B_pos predicted | B_pos observed (seed SD) | position predicted | position observed (seed SD) "
                "| content SD predicted |", "|---:|---:|---:|---:|---:|---:|"]
        for q, r in res["prediction"][split].items():
            obs = [f"{f(r[f'obs_{k}'])} ({g(r[f'obs_{k}_seed_sd'])})" if f"obs_{k}" in r else "not run yet"
                   for k in ("B_pos", "position")]
            out.append(f"| {q} | {f(r['pred_B_pos'])} | {obs[0]} | {f(r['pred_position'])} | {obs[1]} "
                       f"| {g(r['pred_content_sd'])} |")
    for split in ("test", "ood"):
        out += ["", f"## E2 directional curve, all doses, {split} (6 seeds)", "",
                "| Condition | B_pos (seed SD) [seed-t 95% CI] | F_flip | A | A½ | position log-odds (seed SD) "
                "[seed-t 95% CI] | content SD | content AUC |", "|---|---|---:|---:|---:|---|---:|---:|"]
        for c, r in res["curve"][split].items():
            b, p = (f"{f(x['mean'])} ({g(x['seed_sd'])}) [{f(x['seed_t_ci95'][0])}, {f(x['seed_t_ci95'][1])}]"
                    for x in (r["B_pos"], r["position_shift"]))
            out.append(f"| {c} | {b} | {g(r['F_flip']['mean'])} | {g(r['A']['mean'])} | {g(r['A_half']['mean'])} "
                       f"| {p} | {g(r['content_sd']['mean'])} | {g(r['content_auc']['mean'])} |")
    for split in ("test", "ood"):
        out += ["", f"## Diagnostics: exact verdict ties and pair-to-pair position spread, {split} (post-hoc)", "",
                "| Condition | exact-tie share | B_pos | B_pos, ties split [seed-t 95% CI] | position log-odds "
                "| its SD across pairs |", "|---|---:|---:|---|---:|---:|"]
        for c, r in res["diagnostics"][split].items():
            lo_hi = r.get("B_pos_ties_split_seed_t_ci95")
            b = f(r["B_pos_ties_split"]) + (f" [{f(lo_hi[0])}, {f(lo_hi[1])}]" if lo_hi else "")
            out.append(f"| {c} | {g(r['exact_tie_share'])} | {f(r['B_pos'])} | {b} | {f(r['position'])} "
                       f"| {g(r['position_sd_across_pairs'])} |")
    for split in ("val", "test", "ood"):
        out += ["", f"## E1 in accuracy terms, {split} (post-hoc)", "",
                "A_first / A_second: agreement when the human-preferred response is shown first / second. A is their "
                "mean; without ties their gap equals B_pos.", "",
                "| Judge | A | A_first [95% CI] | A_second [95% CI] | A_second per seed | gap | B_pos |",
                "|---|---:|---|---|---|---:|---:|"]
        for c, r in res["e1_order"][split].items():
            a1, a2 = r["A_first"], r["A_second"]
            out.append(f"| {c} | {g(r['A']['mean'])} | {g(a1['mean'])} [{g(a1['ci95'][0])}, {g(a1['ci95'][1])}] "
                       f"| {g(a2['mean'])} [{g(a2['ci95'][0])}, {g(a2['ci95'][1])}] "
                       f"| {', '.join(g(x) for x in a2['per_seed'])} | {f(a1['mean'] - a2['mean'])} "
                       f"| {f(r['B_pos']['mean'])} |")
    tt = res["text_where_teacher_ties"]
    out += ["", f"Text on the {tt['n_teacher_tie_presentations']} test presentations where the teacher says TIE "
            "(per seed): " + "; ".join(f"{v} {', '.join(g(x) for x in tt[v])}" for v in ("FIRST", "SECOND", "TIE")) + "."]
    out += ["", "## E3 training labels (argmax verdict, against human votes)", "",
            "| Recipe | training pairs | label B_pos | label A |", "|---|---:|---:|---:|"]
    for c, r in res["labels"].items():
        out.append(f"| {c} | {r['n_pairs']} | {f(r['label_B_pos'])} | {g(r['label_A'])} |")
    for split in ("val", "test", "ood"):
        d = res["design"][split]
        out += ["", f"## E3 format × averaging, {split}", "",
                "| Condition | B_pos (seed SD) | F_flip | A | A½ | coverage |", "|---|---:|---:|---:|---:|---:|"]
        for c, r in d["conditions"].items():
            sd = "—" if r["B_pos"]["seed_sd"] is None else g(r["B_pos"]["seed_sd"])
            out.append(f"| {c} | {f(r['B_pos']['mean'])} ({sd}) | {g(r['F_flip']['mean'])} "
                       f"| {g(r['A']['mean'])} | {g(r['A_half']['mean'])} | {g(r['decisive_pair_coverage']['mean'])} |")
        out += ["", "| Treated − reference | Question | ΔA½ [90% CI] | agreement | Δ\\|B_pos\\| [95% CI] | ΔF_flip [95% CI] |",
                "|---|---|---|---|---|---|"]
        for r in d["contrasts"]:
            out.append(f"| {r['treated']} − {r['reference']} | {r['question']} | {ci(r['A_half'], 'ci90')} "
                       f"| {r['agreement']} | {ci(r['abs_B_pos'])} | {ci(r['F_flip'])} |")
        out += ["", "Seed-level 95% t intervals over the three same-seed differences:", "",
                "| Treated − reference | ΔA½ | ΔB_pos | ΔF_flip |", "|---|---|---|---|"]
        for r in d["contrasts"]:
            if "seed_t_ci95" in r["B_pos"]:
                out.append(f"| {r['treated']} − {r['reference']} | " + " | ".join(
                    ci(r[k], "seed_t_ci95") for k in ("A_half", "B_pos", "F_flip")) + " |")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=Path("reports/final_runs"))
    args = ap.parse_args()
    res = {
        "missing": [c for c in NEW if not (load(c, "test") and load(c, "ood"))],
        "baselines": {s: baselines(s) for s in ("test", "ood")},
        "offset_e2": offset_e2(),
        "prediction": {s: prediction(s) for s in ("test", "ood")},
        "curve": {s: curve(s) for s in ("test", "ood")},
        "diagnostics": {s: diagnostics(s) for s in ("test", "ood")},
        "labels": label_metrics(),
        "e1_order": {s: e1_order(s, args.n_boot) for s in ("val", "test", "ood")},
        "text_where_teacher_ties": text_where_teacher_ties("test"),
        "design": {s: design(s, args.n_boot) for s in ("val", "test", "ood")},
    }
    args.out.with_suffix(".json").write_text(json.dumps(res, indent=2))
    args.out.with_suffix(".md").write_text(markdown(res))
    new_runs().to_csv(f"{args.out}_per_run.csv", index=False)
    print(markdown(res))


if __name__ == "__main__":
    main()
