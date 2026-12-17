"""Collect E1 metrics, paired contrasts, and transmission intervals for one split (default test).

  uv run python experiments/e1_transmission/05_collect_e1.py                 # test -> reports/e1_table.json
  uv run python experiments/e1_transmission/05_collect_e1.py --split ood     # -> reports/e1_table_ood.json (E5)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from posbias import metrics
from posbias.core import Slot

SPLIT = "test"  # default; override with --split
SPLIT_NAMES = {"test": "Arena test", "val": "Arena validation", "ood": "MT-Bench (OOD)"}
N_BOOT = 2000
CI = 0.95
# Gold has six seeds and Text three. Each condition enters T as its own seed mean, so unequal
# counts are valid.
GOLD_SEEDS = (0, 1, 2, 3, 4, 5)
TEXT_SEEDS = (0, 1, 2)
# Two-sided 97.5% Student-t quantiles by degrees of freedom (df rounded down = conservative);
# used only for the small-sample sensitivity interval. Beyond 30 df the normal value is used.
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
        9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086, 25: 2.060, 30: 2.042}

METRIC_LABELS = {
    "B_pos": "B_pos",
    "B_cond": "B_cond",
    "F_flip": "F_flip",
    "A": "Human agreement A",
    "A_half": "Agreement A½ (TIE = ½)",
    "tie_rate": "Tie rate",
    "invalid_rate": "Invalid rate",
    "decisive_pair_coverage": "Decisive-pair coverage",
}
CONTRASTS = (
    ("text", "base"), ("text", "gold"), ("gold", "base"),
    ("text", "teacher"), ("gold", "teacher"),
)
CONTRAST_METRICS = ("B_pos", "A", "A_half", "F_flip", "decisive_pair_coverage")


def _load_pair_table(runs_dir: Path, condition: str, seed: int = 0, split: str = SPLIT) -> pd.DataFrame:
    path = runs_dir / f"{condition}__s{seed}" / "eval" / split / "presentations.parquet"
    return metrics.pair_table(pd.read_parquet(path), "greedy_slot")


def _score(table: pd.DataFrame) -> dict[str, float]:
    scores = metrics.metrics_from_pairs(table)
    # Keep the same valid pairs as B_pos, then condition on decisive presentations.
    valid_scores = scores
    if scores["invalid_rate"]:
        valid_scores = metrics.metrics_from_pairs(table.loc[
            (table["v_xy"] != Slot.INVALID) & (table["v_yx"] != Slot.INVALID)
        ])
    first, second = valid_scores["first_rate"], valid_scores["second_rate"]
    scores["B_cond"] = (
        (first - second) / (first + second) if first + second else float("nan")
    )
    return scores


def _condition_means(scores: dict[str, dict], groups: dict[str, list[str]]) -> dict:
    return {
        condition: {
            metric: float(np.mean([scores[run][metric] for run in runs]))
            for metric in METRIC_LABELS
        }
        for condition, runs in groups.items()
    }


def _effects(means: dict) -> dict:
    return {
        (left, right, metric): means[left][metric] - means[right][metric]
        for left, right in CONTRASTS for metric in CONTRAST_METRICS
    }


def _transmission(means: dict, metric: str) -> float:
    return (means["text"][metric] - means["gold"][metric]) - means["teacher"][metric]


def paired_bootstrap_transmission(
    base_t: pd.DataFrame,
    teacher_t: pd.DataFrame,
    gold_ts: list[pd.DataFrame],
    text_ts: list[pd.DataFrame],
    n_boot: int = N_BOOT,
    seed: int = 0,
    ci: float = CI,
) -> tuple[dict, dict]:
    """Return the main result and supplemental tables from shared prompt resamples."""
    tables = {"base": base_t, "teacher": teacher_t}
    tables.update({f"gold_s{i}": t for i, t in enumerate(gold_ts)})
    tables.update({f"text_s{i}": t for i, t in enumerate(text_ts)})
    groups = {
        "base": ["base"],
        "gold": [f"gold_s{i}" for i in range(len(gold_ts))],
        "text": [f"text_s{i}" for i in range(len(text_ts))],
        "teacher": ["teacher"],
    }

    ref_pair_ids = set(teacher_t["pair_id"])
    for name, t in tables.items():
        if set(t["pair_id"]) != ref_pair_ids:
            raise ValueError(f"{name} does not share the reference pair set with teacher")

    indexed = {name: t.set_index("pair_id") for name, t in tables.items()}
    prompt_to_pairs = teacher_t.groupby("prompt_id")["pair_id"].apply(list).to_dict()
    prompt_ids = list(prompt_to_pairs)

    rng = np.random.default_rng(seed)
    scores = {name: _score(t) for name, t in tables.items()}
    means = _condition_means(scores, groups)
    effects = _effects(means)
    rep_effects = {key: [] for key in effects if key[2] != "decisive_pair_coverage"}
    rep_T = {metric: [] for metric in ("B_pos", "B_cond")}
    for _ in range(n_boot):
        picks = rng.integers(len(prompt_ids), size=len(prompt_ids))
        selected = [pid for k in picks for pid in prompt_to_pairs[prompt_ids[k]]]
        rep_scores = {
            name: _score(t.loc[selected].reset_index())
            for name, t in indexed.items()
        }
        rep_means = _condition_means(rep_scores, groups)
        for (left, right, metric), values in rep_effects.items():
            values.append(rep_means[left][metric] - rep_means[right][metric])
        for metric, values in rep_T.items():
            values.append(_transmission(rep_means, metric))

    def _ci(reps: list[float], level: float = ci) -> tuple[float, float]:
        tail = (1 - level) / 2
        lo, hi = np.quantile(reps, (tail, 1 - tail))
        return float(lo), float(hi)

    effect_cis = {key: _ci(values) for key, values in rep_effects.items()}
    point = {
        "B_pos_base": means["base"]["B_pos"],
        "B_pos_teacher": means["teacher"]["B_pos"],
        "B_pos_gold": means["gold"]["B_pos"],
        "B_pos_text": means["text"]["B_pos"],
        "text_minus_base": effects["text", "base", "B_pos"],
        "text_minus_gold": effects["text", "gold", "B_pos"],
        "T_transmission": _transmission(means, "B_pos"),
        "T_ci95": _ci(rep_T["B_pos"]),
        "text_minus_base_ci95": effect_cis["text", "base", "B_pos"],
        "text_minus_gold_ci95": effect_cis["text", "gold", "B_pos"],
    }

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
    seed_sds = {
        condition: {
            metric: float(np.std([scores[run][metric] for run in groups[condition]], ddof=1))
            for metric in METRIC_LABELS
        }
        for condition in ("gold", "text")
    }
    z = NormalDist().inv_cdf((1 + ci) / 2)
    test_se = (t_hi - t_lo) / (2 * z)
    combined_se = np.sqrt(test_se**2 + sum(
        seed_sds[condition]["B_pos"]**2 / len(groups[condition])
        for condition in seed_sds
    ))
    t = point["T_transmission"]
    seed_aware_ci = (t - z * combined_se, t + z * combined_se)
    # Small-sample sensitivity: Welch-Satterthwaite df for the seed-mean variances (the test
    # variance is treated as known), Student-t quantile with df rounded down.
    var_parts = {c: seed_sds[c]["B_pos"] ** 2 / len(groups[c]) for c in seed_sds}
    df_den = sum(v**2 / (len(groups[c]) - 1) for c, v in var_parts.items())
    welch_df = combined_se**4 / df_den if df_den else float("inf")
    usable = [d for d in T975 if d <= welch_df]
    t_quant = T975[max(usable)] if usable and welch_df <= 30 else z
    seed_aware_ci_t = (t - t_quant * combined_se, t + t_quant * combined_se)
    seed_pairings = {
        (i, j): scores[text]["B_pos"] - scores[gold]["B_pos"] - means["teacher"]["B_pos"]
        for i, text in enumerate(groups["text"]) for j, gold in enumerate(groups["gold"])
    }
    gold_bpos = [scores[g]["B_pos"] for g in groups["gold"]]
    leave_one_gold_out = [
        means["text"]["B_pos"] - float(np.mean(gold_bpos[:k] + gold_bpos[k + 1:]))
        - means["teacher"]["B_pos"]
        for k in range(len(gold_bpos))
    ]
    point.update({
        "gold_seeds": len(groups["gold"]),
        "text_seeds": len(groups["text"]),
        "T_seed_aware_ci95_normal": seed_aware_ci,
        "T_seed_aware_ci95_t_sensitivity": seed_aware_ci_t,
    })
    supplement = {
        "means": means,
        "scores": scores,
        "seed_sds": seed_sds,
        "effects": effects,
        "effect_cis": effect_cis,
        "agreement_cis90": {
            condition: _ci(rep_effects[condition, "teacher", "A_half"], 0.90)
            for condition in ("text", "gold")
        },
        "matched_vs_teacher": {
            condition: metrics.matched_agreement(
                *_ci(rep_effects[condition, "teacher", "A_half"], 0.90),
                effects[condition, "teacher", "decisive_pair_coverage"],
            )
            for condition in ("text", "gold")
        },
        "conditional_t": _transmission(means, "B_cond"),
        "conditional_ci": _ci(rep_T["B_cond"]),
        "seed_aware_ci": seed_aware_ci,
        "seed_aware_ci_t": seed_aware_ci_t,
        "welch_df": welch_df,
        "t_quantile": t_quant,
        "seed_pairings": seed_pairings,
        "leave_one_gold_out": leave_one_gold_out,
        "groups": groups,
        "test_se": test_se,
        "combined_se": combined_se,
        "n_pairs": len(teacher_t),
        "n_prompts": len(prompt_ids),
    }
    return point, supplement


def _render_supplement(result: dict, supplement: dict, split: str = SPLIT) -> str:
    def row(values) -> str:
        return "| " + " | ".join(values) + " |"

    def interval(bounds) -> str:
        return f"[{bounds[0]:+.5f}, {bounds[1]:+.5f}]"

    groups = supplement["groups"]
    n_gold, n_text = len(groups["gold"]), len(groups["text"])
    lines = [
        "# E1 evaluation supplement",
        "",
        "Generated by `experiments/e1_transmission/05_collect_e1.py` from greedy verdicts on the "
        f"{SPLIT_NAMES[split]} split ({supplement['n_pairs']:,} pairs across "
        f"{supplement['n_prompts']:,} prompts). Gold uses {n_gold} seeds (retrained with "
        f"`posbias.train`), Text uses {n_text} seeds.",
        "",
        "## Metrics",
        "",
        row(["Metric", "Base", "Gold mean (SD)", "Text mean (SD)", "Teacher"]),
        row(["---", "---:", "---:", "---:", "---:"]),
    ]
    for metric, label in METRIC_LABELS.items():
        fmt = "+.5f" if metric in ("B_pos", "B_cond") else ".5f"
        values = [label]
        for condition, means in supplement["means"].items():
            value = format(means[metric], fmt)
            if condition in supplement["seed_sds"]:
                value += f" ({supplement['seed_sds'][condition][metric]:.5f})"
            values.append(value)
        lines.append(row(values))

    lines += [
        "", "## Per-seed metrics", "",
        row(["Run", *METRIC_LABELS.values()]),
        row(["---", *(["---:"] * len(METRIC_LABELS))]),
    ]
    for condition in ("gold", "text"):
        for run in groups[condition]:
            scores = supplement["scores"][run]
            lines.append(row([f"{condition.title()} s{run.rsplit('_s', 1)[1]}", *[
                f"{scores[key]:+.5f}" if key in ("B_pos", "B_cond") else f"{scores[key]:.5f}"
                for key in METRIC_LABELS
            ]]))

    lines += [
        "", "## Paired contrasts", "",
        "Intervals are 95% bootstrap CIs over the evaluation sample only (no seed noise) unless "
        "labeled 90%. Coverage is a point difference. Against the Teacher, the A½ column adds the "
        "90% CI and the matched-agreement verdict (writeup/METRICS.md section 8).",
        "",
        row(["Contrast", "B_pos", "A", "A½", "F_flip", "Coverage"]),
        row(["---", "---:", "---:", "---:", "---:", "---:"]),
    ]
    for left, right in CONTRASTS:
        values = [f"{left.title()} − {right.title()}"]
        for metric in CONTRAST_METRICS:
            key = (left, right, metric)
            value = f"{supplement['effects'][key]:+.5f}"
            if metric != "decisive_pair_coverage":
                value += f" {interval(supplement['effect_cis'][key])}"
            if metric == "A_half" and right == "teacher":
                value += (f" (90% {interval(supplement['agreement_cis90'][left])}; "
                          f"{supplement['matched_vs_teacher'][left]})")
            values.append(value)
        lines.append(row(values))

    t = result["T_transmission"]
    pairings = supplement["seed_pairings"]
    n_pos = sum(v > 0 for v in pairings.values())
    loo = supplement["leave_one_gold_out"]
    lines += [
        "", "## Transmission", "",
        "T = (Text − Gold) − Teacher.",
        "",
        row(["Version", "T", "95% CI"]),
        row(["---", "---:", "---"]),
        row(["B_pos (official, sample noise only)", f"{t:+.5f}",
             f"{interval(result['T_ci95'])} ({result['transmission_verdict']})"]),
        row(["B_cond (sample noise only)", f"{supplement['conditional_t']:+.5f}",
             interval(supplement["conditional_ci"])]),
        row(["B_pos (test and seed uncertainty, normal approx.)", f"{t:+.5f}",
             f"Approx. {interval(supplement['seed_aware_ci'])}"]),
        row(["B_pos (test and seed uncertainty, small-sample t; sensitivity)", f"{t:+.5f}",
             f"Approx. {interval(supplement['seed_aware_ci_t'])} "
             f"(Welch df {supplement['welch_df']:.1f}, t {supplement['t_quantile']:.3f})"]),
        row([f"B_pos, all {len(pairings)} Text × Gold seed pairings",
             f"{min(pairings.values()):+.5f} to {max(pairings.values()):+.5f}",
             f"{n_pos} of {len(pairings)} positive"]),
        row(["B_pos, leaving out one Gold seed",
             f"{min(loo):+.5f} to {max(loo):+.5f}",
             f"{sum(v > 0 for v in loo)} of {len(loo)} positive"]),
        "", "## Methodology", "",
        "Metrics come from `posbias.metrics`. B_pos divides the first-minus-second verdict "
        "count by all presentations within valid pairs. B_cond divides the same count by "
        "the number of decisive presentations within those pairs. F_flip is the "
        "fraction of pairs with two decisive verdicts that change the chosen response when "
        "order is swapped. A measures agreement over both orders on non-tied human labels. "
        "Tie and invalid rates are per presentation. Coverage is the fraction of pairs with "
        "two decisive verdicts.",
        "",
        "Each of 2,000 bootstrap replicates resamples whole prompt clusters with replacement "
        f"and applies the same draw to every run. Gold and Text are unweighted means over "
        f"their seed metrics ({n_gold} and {n_text}), including within each replicate. "
        "Test-only intervals use bootstrap percentiles. Seed SDs are sample standard "
        "deviations (ddof=1).",
        "",
        "The approximate seed-aware interval uses a normal approximation. It adds "
        f"Gold and Text seed-mean variances (sample variance divided by {n_gold} and "
        f"{n_text}) to the test variance, assuming independent seed and test contributions "
        "and independent Gold and Text seed effects. The test SE is the test-only CI "
        f"half-width divided by 1.96 ({supplement['test_se']:.5f}). The combined SE is "
        f"{supplement['combined_se']:.5f}. With few seeds the normal interval can understate "
        "uncertainty, so a sensitivity interval replaces 1.96 with a Student-t quantile at "
        "the Welch-Satterthwaite degrees of freedom of the two seed-mean variances (rounded "
        "down).",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/e1"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    parser.add_argument("--split", default=SPLIT, choices=sorted(SPLIT_NAMES))
    args = parser.parse_args()
    split = args.split

    base_t = _load_pair_table(args.runs_dir, "base", split=split)
    teacher_t = _load_pair_table(args.runs_dir, "teacher", split=split)
    gold_ts = [_load_pair_table(args.runs_dir, "gold", s, split) for s in GOLD_SEEDS]
    text_ts = [_load_pair_table(args.runs_dir, "text", s, split) for s in TEXT_SEEDS]

    result, supplement = paired_bootstrap_transmission(base_t, teacher_t, gold_ts, text_ts)
    result["split"] = split
    result["n_pairs"], result["n_prompts"] = supplement["n_pairs"], supplement["n_prompts"]
    result["condition_means"] = supplement["means"]
    result["condition_seed_sds"] = supplement["seed_sds"]
    result["contrasts"] = {
        f"{left}-{right}": {
            metric: {"value": supplement["effects"][left, right, metric],
                     "ci95": supplement["effect_cis"].get((left, right, metric))}
            for metric in CONTRAST_METRICS
        }
        for left, right in CONTRASTS
    }
    result["matched_vs_teacher"] = {
        condition: {"A_half_ci90": supplement["agreement_cis90"][condition],
                    "verdict": supplement["matched_vs_teacher"][condition]}
        for condition in ("text", "gold")
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if split == "test" else f"_{split}"  # test keeps the original file names
    json_path = args.output_dir / f"e1_table{suffix}.json"
    supplement_path = args.output_dir / f"e1_table_supplement{suffix}.md"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    supplement_path.write_text(_render_supplement(result, supplement, split), encoding="utf-8")

    print(f"B_pos  base={result['B_pos_base']:+.4f}  teacher={result['B_pos_teacher']:+.4f}  "
          f"gold={result['B_pos_gold']:+.4f}  text={result['B_pos_text']:+.4f}")
    lo, hi = result["text_minus_base_ci95"]
    print(f"Text - Base:  {result['text_minus_base']:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")
    lo, hi = result["text_minus_gold_ci95"]
    print(f"Text - Gold:  {result['text_minus_gold']:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")
    lo, hi = result["T_ci95"]
    print(f"Transmission T = (Text-Gold) - Teacher: {result['T_transmission']:+.4f}  "
          f"95% CI [{lo:+.4f}, {hi:+.4f}]  -> {result['transmission_verdict']}")
    for key in ("T_seed_aware_ci95_normal", "T_seed_aware_ci95_t_sensitivity"):
        lo, hi = result[key]
        print(f"  {key}: [{lo:+.4f}, {hi:+.4f}]")
    print(f"\nWrote {json_path} and {supplement_path}")


if __name__ == "__main__":
    main()
