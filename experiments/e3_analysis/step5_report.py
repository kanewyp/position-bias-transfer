"""Render the E3 publication bundle from validated Step 1–4 CSVs."""

from __future__ import annotations

import argparse
import csv
from fractions import Fraction
import hashlib
import itertools
import math
import os
from pathlib import Path
import statistics
import tempfile

from posbias.metrics import matched_agreement

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "step5_outputs"
SPLITS = ("val", "test", "ood")
RECIPES = ("soft-t1", "soft-t2", "soft-t4", "swapfilter", "rand-swapsize", "strat-swapsize")
MODELS = (*RECIPES, "text", "teacher")
METRICS = ("A", "A_half", "B_pos", "abs_B_pos", "F_flip", "decisive_pair_coverage", "tie_rate",
           "invalid_rate")
COVERAGE = "decisive_pair_coverage"
CONTRAST_METRICS = ("A", "A_half", "B_pos", "abs_B_pos", "F_flip", COVERAGE)
LABEL = dict(zip(MODELS, ("Soft-T1", "Soft-T2", "Soft-T4", "SwapFilter", "Random control",
                          "Stratified control", "Text", "Teacher"), strict=True))
VARIANTS = {"teacher_forced_ab": "Teacher forced A/B",
            "teacher_decisive_subset": "Teacher-decisive subset", "B_cond": "Conditional bias"}
METRIC_LABEL = dict(zip(METRICS, ("Agreement A", "Agreement A½", "Signed B_pos", "Absolute B_pos",
                                  "F_flip", "Decisive coverage", "Tie rate", "Invalid rate"),
                        strict=True))
FILES = {
    "units": ("completeness.csv", ("split", "condition", "seed")),
    "baselines": ("baseline_inventory.csv", ("split", "condition", "seed")),
    "alignment": ("alignment_summary.csv", ("split", "condition", "seed")),
    "raw": ("metrics_long.csv", ("split", "condition", "seed")),
    "seed": ("seed_summary.csv", ("split", "condition", "metric")),
    "paired": ("paired_comparisons.csv", ("split", "left", "right", "metric")),
    "selection": ("h2_temperature_selection.csv", ("temperature",)),
    "temp": ("h2_temperature_summary.csv", ("split", "condition", "metric")),
    "bins": ("h2_confidence_bins.csv", ("split", "condition", "bin", "metric")),
    "interactions": ("h2_interactions.csv", ("split", "metric")),
    "h3": ("h3_comparisons.csv", ("split", "right", "metric")),
    "primary": ("step4_matched_primary.csv", ("split", "recipe", "aggregation")),
    "sensitivity": ("step4_sensitivity.csv", ("split", "variant", "recipe", "aggregation")),
    "frontier": ("step4_frontier.csv", ("split", "condition", "aggregation")),
}
FIGURES = (
    ("fig1_temperature_bias.png", "h2_temperature_summary.csv"),
    ("fig2_temperature_agreement.png", "h2_temperature_summary.csv; h2_temperature_selection.csv"),
    ("fig3_agreement_bias_frontier.png", "step4_frontier.csv; seed_summary.csv"),
    ("fig4_matched_agreement.png", "step4_matched_primary.csv"),
    ("fig5_h3_filtering_effects.png", "h3_comparisons.csv"),
    ("fig6_h2_confidence_interaction.png", "h2_interactions.csv"),
)


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def close(a, b, detail):
    require(math.isclose(float(a), float(b), rel_tol=1e-11, abs_tol=1e-12), detail)


def load(root):
    data, hashes = {}, {}
    for name, (file, fields) in FILES.items():
        path = root / file
        index = {}
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                key = tuple(row[field] for field in fields)
                require(key not in index, f"{file}: duplicate key {key}")
                index[key] = row
        data[name] = index
        hashes[file] = hashlib.sha256(path.read_bytes()).hexdigest()
    return data, hashes


def val_selection(seed):
    return min(("1", "2", "4"), key=lambda t: (-float(seed["val", f"soft-t{t}", "A"]["mean"]), int(t)))


def interval(row, prefix=""):
    lo, hi = (float(row[f"{prefix}ci95_{end}"]) for end in ("low", "high"))
    require(math.isfinite(lo) and math.isfinite(hi) and lo <= hi, "Invalid saved 95% interval")
    return lo, hi


def validate(data):
    d = data
    expected = {(s, m, seed) for s, m in itertools.product(SPLITS, MODELS)
                for seed in ("0",) if m == "teacher"}
    expected |= set(itertools.product(SPLITS, MODELS[:-1], ("0", "1", "2")))
    inventory = d["units"] | d["baselines"]
    require(len(d["units"]) == 54 and len(d["baselines"]) == 12, "Unexpected inventory counts")
    require(set(inventory) == set(d["alignment"]) == set(d["raw"]) == expected,
            "Step 1 units and alignments differ")
    for key, row in inventory.items():
        align = d["alignment"][key]
        require(row["status"] == d["raw"][key]["unit_status"] == "complete"
                and align["pair_alignment"] == "aligned" and align["prediction_status"] == "valid",
                f"Step 1 unit incomplete or misaligned: {key}")
        close(row["n_pairs"], align["observed_pairs"], f"Pair count mismatch: {key}")
    for s, m, metric in itertools.product(SPLITS, MODELS, METRICS):
        row = d["seed"][s, m, metric]
        seeds = ("0",) if m == "teacher" else ("0", "1", "2")
        require(row["status"] == "ok" and int(row["n_seeds"]) == len(seeds), "Invalid seed summary")
        if f"greedy_{metric}" not in d["raw"][s, m, "0"]:
            continue  # derived in Step 2 from the saved verdicts and checked there (A_half)
        raw = [float(d["raw"][s, m, seed][f"greedy_{metric}"]) for seed in seeds]
        for seed, value in zip(seeds, raw, strict=True):
            close(value, row[f"s{seed}"], "Seed value differs from Step 1")
        close(statistics.mean(raw), row["mean"], "Seed mean differs from Step 1")
        if m == "teacher":
            require(not any(row[k] for k in ("s1", "s2", "sample_sd")), "Teacher has fabricated spread")
        else:
            close(statistics.stdev(raw), row["sample_sd"], "Seed SD differs from Step 1")
    selected = val_selection(d["seed"])
    for t in ("1", "2", "4"):
        row = d["selection"][t,]
        close(row["mean"], d["seed"]["val", f"soft-t{t}", "A"]["mean"], "Val selection mean differs")
        require(row["split"] == "val" and row["selected_temperature"] == selected
                and (row["selected"] == "True") == (t == selected), "Invalid Val-only selection")
    paired_keys = ("difference", "difference_seed_sd", "ci95_low", "ci95_high",
                   "difference_s0", "difference_s1", "difference_s2")
    for s, m, metric in itertools.product(SPLITS, RECIPES[:3], ("A", "B_pos", "F_flip", COVERAGE)):
        row = d["temp"][s, m, metric]
        require(row["status"] == row["vs_text_status"] == "complete"
                and (row["selected"] == "True") == (row["temperature"] == selected),
                "Temperature row invalid")
        for field in ("mean", "sample_sd"):
            close(row[field], d["seed"][s, m, metric][field], "Temperature point differs from Step 2")
        for field in paired_keys:
            close(row["vs_text_" + field], d["paired"][s, m, "text", metric][field],
                  "Temperature contrast differs from Step 2")
        interval(row, "vs_text_")
    for s, ref, metric in itertools.product(SPLITS, ("text", *RECIPES[4:]), CONTRAST_METRICS):
        row = d["h3"][s, ref, metric]
        require(row["status"] == "complete" and row["valid_replicates"] == "2000"
                and row["undefined_replicates"] == "0", "Invalid H3 contrast")
        for field in paired_keys:
            close(row[field], d["paired"][s, "swapfilter", ref, metric][field], "H3 differs from Step 2")
        interval(row)
    for s, metric in itertools.product(SPLITS, ("B_pos", "A")):
        row = d["interactions"][s, metric]
        require(row["status"] == "ok" and row["temperature"] == selected
                and row["valid_replicates"] == "2000" and row["undefined_replicates"] == "0",
                "Invalid H2 interaction")
        for b in ("low", "high"):
            effect = float(d["bins"][s, f"soft-t{selected}", b, metric]["mean"]) - float(
                d["bins"][s, "text", b, metric]["mean"])
            close(effect, row[f"{b}_effect"], "H2 bin effect differs")
        close(float(row["low_effect"]) - float(row["high_effect"]), row["interaction"],
              "H2 interaction differs from bin effects")
        interval(row)
    for s, m, agg in itertools.product(SPLITS, MODELS[:-1], ("seed_mean", "s0", "s1", "s2")):
        row = d["primary"][s, m, agg]
        front = d["frontier"][s, m, agg]
        verify_match(row, "PRIMARY")
        for metric in METRICS:
            source = d["seed"][s, m, metric]["mean" if agg == "seed_mean" else agg]
            close(source, row[f"student_{metric}"], "Matched-agreement point differs from seed summary")
            close(d["seed"][s, "teacher", metric]["mean"], row[f"teacher_{metric}"],
                  "Matched-agreement Teacher differs from seed summary")
        close(front["A"], row["student_A"], "Frontier Agreement differs")
        close(front["abs_B_pos"], row["student_abs_B_pos"], "Frontier absolute bias differs")
        require(all(front[k] == row[k] for k in ("match_status", "frontier_improvement")),
                "Frontier eligibility differs from the matched-agreement table")
        for variant in VARIANTS:
            check = d["sensitivity"][s, variant, m, agg]
            verify_match(check, "ROBUSTNESS", variant)
            if variant == "B_cond":
                for field in ("delta_A_half", "delta_A_half_ci90_two_sided_low",
                              "delta_A_half_ci90_two_sided_high", f"delta_{COVERAGE}"):
                    close(check[field], row[field], "Unchanged population has different matching statistic")
    for s in SPLITS:
        row = d["frontier"][s, "teacher", "single_reference"]
        for metric in ("A", "abs_B_pos"):
            close(row[metric], d["seed"][s, "teacher", metric]["mean"], "Teacher frontier point differs")
        require(row["match_status"] == "reference" and not row["frontier_improvement"],
                "Teacher frontier role invalid")
    return selected


def verify_match(row, scope, variant=None):
    require(row["scope"] == scope and row["variant"] == (variant or "primary")
            and row["issue"] == "" and row["n_boot"] == "2000", "Invalid Step 4 scope or source")
    lo, hi = (float(row[f"delta_A_half_ci90_two_sided_{end}"]) for end in ("low", "high"))
    n, k = int(row["n_pairs"]), int(row["n_student_seeds"])
    gap = Fraction(round(float(row["student_" + COVERAGE]) * n * k), n * k) - Fraction(
        round(float(row["teacher_" + COVERAGE]) * n), n)
    close(gap, row["delta_" + COVERAGE], "Saved coverage gap differs")
    verdict = matched_agreement(lo, hi, gap)
    require((row["agreement_pass"], row["coverage_pass"], row["match_status"])
            == (str(lo > -0.02), str(gap >= Fraction(-3, 100)), verdict),
            "Saved verdict conflicts with the matched-agreement rule")
    bias = "abs_B_cond" if variant == "B_cond" else "abs_B_pos"
    _, upper = interval(row, f"delta_{bias}_")
    matched = verdict == "matched"
    success = matched and upper < 0 and float(row[f"delta_{bias}"]) < 0
    require(row["frontier_improvement"] == (str(success) if scope == "PRIMARY" else ""),
            "Invalid frontier claim")
    require(row["matched_bias_status"] == ("lower_bias_supported" if success else
            "lower_bias_not_supported" if matched else "not_eligible"), "Invalid bias verdict")


def h3_verdicts(d, split):
    """SwapFilter vs each control under the matched-agreement rule, from Step 2 contrasts."""
    rows = []
    for ref in ("text", "rand-swapsize", "strat-swapsize"):
        a = d["paired"][split, "swapfilter", ref, "A_half"]
        gap = float(d["paired"][split, "swapfilter", ref, COVERAGE]["difference"])
        lo, hi = float(a["ci90_two_sided_low"]), float(a["ci90_two_sided_high"])
        rows.append((ref, float(a["difference"]), lo, hi, gap, matched_agreement(lo, hi, gap)))
    return rows


def tables(d):
    test = []
    for m in MODELS:
        row = dict(split="test", condition=m, n_seeds=1 if m == "teacher" else 3,
                   n_pairs=d["raw"]["test", m, "0"]["greedy_n_pairs"].split(".")[0],
                   role="single_teacher_reference" if m == "teacher" else "student")
        for metric in METRICS:
            seed = d["seed"]["test", m, metric]
            row.update({f"{metric}_mean": seed["mean"], f"{metric}_sample_sd": seed["sample_sd"]})
        test.append(row)
    return (
        test,
        list(d["temp"].values()),
        list(d["h3"].values()),
        [r for r in d["primary"].values() if r["aggregation"] == "seed_mean"],
        [r for r in d["sensitivity"].values() if r["aggregation"] == "seed_mean"],
    )


def f(value, signed=False):
    return "—" if value == "" else format(float(value), "+.4f" if signed else ".4f")


def ci(row, name="difference", prefix=""):
    return f"{f(row[name], True)} [{f(row[prefix+'ci95_low'], True)}, {f(row[prefix+'ci95_high'], True)}]"


def md(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join(["---"] * len(headers)) + " |",
                      *("| " + " | ".join(map(str, row)) + " |" for row in rows)])


def table_markdown(all_tables, chosen):
    test, temp, h3, primary, post = all_tables
    def spread(mean, sd):
        return f(mean) if not sd else f"{f(mean)} ± {f(sd)}"
    matching = lambda r: (r["split"].upper(), LABEL[r["recipe"]], f(r["delta_A_half"], True),
                          f"[{f(r['delta_A_half_ci90_two_sided_low'], True)}, "
                          f"{f(r['delta_A_half_ci90_two_sided_high'], True)}]",
                          f(r["delta_" + COVERAGE], True))
    return (
        ("# Table 1. Recipe comparison on Test", "Three-seed mean ± sample SD for students. "
         "Teacher is one reference run. Rates are fractions.",
         md(["Recipe", "Seeds", "Pairs", *METRIC_LABEL.values()],
            ([LABEL[r["condition"]], r["n_seeds"], r["n_pairs"],
              *(spread(r[k+"_mean"], r[k+"_sample_sd"]) for k in METRICS)] for r in test))),
        ("# Table 2. Soft temperature comparison", f"T*={chosen} selected by mean Val Agreement only. "
         "Mean ± seed SD. Contrast brackets are paired 95% prompt-bootstrap CIs.",
         md(["Split", "Temperature", "Metric", "Mean ± seed SD", "Soft − Text [95% CI]"],
            ((r["split"].upper(), "T=" + r["temperature"] + (" (T*)" if r["selected"] == "True" else ""),
              METRIC_LABEL[r["metric"]], spread(r["mean"], r["sample_sd"]),
              ci(r, "vs_text_difference", "vs_text_")) for r in temp))),
        ("# Table 3. Filtering and controls", "SwapFilter minus reference. Brackets are paired 95% "
         "prompt-bootstrap CIs. Seed SD and individual seed differences are descriptive.",
         md(["Split", "Reference", "Metric", "Difference [95% CI]", "Seed SD", "s0 / s1 / s2"],
            ((r["split"].upper(), LABEL[r["right"]], METRIC_LABEL[r["metric"]], ci(r),
              f(r["difference_seed_sd"]), " / ".join(f(r[f"difference_s{i}"], True) for i in range(3)))
             for r in h3))),
        ("# Table 4. Matched agreement with the Teacher", "Student minus Teacher. A½ scores a TIE "
         "verdict ½; the 90% CI is the 5th–95th percentile of paired prompt-bootstrap draws. "
         "Matched: lower end > −0.02 and coverage at most 0.03 below the Teacher's; inferior: upper "
         "end < −0.02; otherwise inconclusive. Frontier: matched and Δ absolute bias 95% CI below 0.",
         md(["Split", "Student", "Δ A½", "90% CI", "Δ coverage", "Verdict",
             "Δ absolute B_pos [95% CI]", "Below Teacher"],
            ((*matching(r), r["match_status"], ci(r, "delta_abs_B_pos", "delta_abs_B_pos_"),
              "yes" if r["frontier_improvement"] == "True" else "no") for r in primary))),
        ("# Table 5. Robustness checks", "The same rule with the Teacher's ties neutralised in two "
         "ways, and with bias measured as B_cond. Brackets are paired 95% prompt-bootstrap CIs for "
         "absolute bias differences.",
         md(["Split", "Student", "Δ A½", "90% CI", "Δ coverage", "Check",
             "Bias metric", "Δ absolute bias [95% CI]", "Verdict"],
            ((*matching(r), VARIANTS[r["variant"]], r["position_bias_metric"],
              ci(r, f"delta_abs_{r['position_bias_metric']}", f"delta_abs_{r['position_bias_metric']}_"),
              r["match_status"]) for r in post))),
    )


def figures(d, chosen, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "figure.dpi": 120})
    split_colors = ("#0072B2", "#D55E00", "#009E73")
    colors = ("#4B78AD", "#6A62A9", "#A45A8B", "#00876B", "#CD7029", "#AC872F",
              "#617181", "#181C20")
    markers = ("o", "s", "^", "D", "v", "P", "X", "*")

    def save(fig, index):
        name, source = FIGURES[index]
        with (output / name).open("xb") as file:
            fig.savefig(file, format="png", dpi=300, bbox_inches="tight", pad_inches=.16,
                        metadata={"Title": name, "Description": f"Saved statistics: {source}"})
        plt.close(fig)

    for index, metric in enumerate(("B_pos", "A")):
        fig, ax = plt.subplots(figsize=(7.2, 4.4), layout="constrained")
        for split, color, marker, offset in zip(SPLITS, split_colors, ("o", "s", "^"), (-.04, 0, .04)):
            points = [d["temp"][split, model, metric] for model in RECIPES[:3]]
            ax.errorbar([n+offset for n in (1, 2, 4)], [float(r["mean"]) for r in points],
                        yerr=[float(r["sample_sd"]) for r in points], label=split.upper(),
                        color=color, marker=marker, capsize=4, linewidth=1.4)
        ax.set(xticks=[1, 2, 4], xlabel="Distillation temperature", ylabel=METRIC_LABEL[metric],
               ylim=(0, 1) if metric == "A" else (0, .40))
        if metric == "A":
            ax.axvline(int(chosen), color="#9099A3", linestyle="--", linewidth=1, zorder=0)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=.22)
        ax.legend(frameon=False, loc="best")
        fig.suptitle("Temperature and signed position bias" if index == 0
                     else "Temperature and human agreement", fontweight="bold")
        ax.set_title("Mean ± sample SD across three seeds" + (
            "" if index == 0 else f" · T* = {chosen} selected on Val A only"), fontsize=9)
        save(fig, index)

    fig, axes = plt.subplots(1, 3, figsize=(11, 4.1), sharex=True, sharey=True)
    for ax, split in zip(axes, SPLITS):
        for model, color, marker in zip(MODELS, colors, markers):
            row = d["frontier"][split, model, "single_reference" if model == "teacher" else "seed_mean"]
            x, y = float(row["A"]), float(row["abs_B_pos"])
            if row["descriptive_nondominated"] == "True":
                ax.scatter(x, y, s=180, facecolors="none", edgecolors="#30383F", linewidths=1, zorder=3)
            ax.scatter(x, y, color=color, marker=marker, s=64 if model != "teacher" else 110,
                       zorder=4, label=LABEL[model])
        ax.set(title=split.upper(), xlabel="Agreement A", xlim=(.53, .86), ylim=(0, .34))
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=.20)
    axes[0].set_ylabel("Mean absolute B_pos")
    fig.suptitle("Agreement–absolute bias frontier", fontweight="bold", y=.98)
    fig.text(.5, .905, "Rings mark descriptive nondominance · Matched-agreement verdicts are in Table 4",
             fontsize=9, ha="center")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, ncol=4, loc="lower center", frameon=False, fontsize=9)
    fig.subplots_adjust(top=.81, bottom=.25, left=.08, right=.98, wspace=.12)
    save(fig, 2)

    fig, axes = plt.subplots(1, 3, figsize=(11, 4.6), sharex=True, sharey=True, layout="constrained")
    students = list(reversed(MODELS[:-1]))
    verdict_color = {"matched": "#00876B", "inconclusive": "#AC872F", "inferior": "#B4463C",
                     "abstains_more": "#617181"}
    for ax, split in zip(axes, SPLITS):
        ax.axvspan(-.08, -.02, color="#F3E1DE", zorder=0)
        ax.axvline(-.02, color="#B4463C", linestyle="--", linewidth=1)
        ax.axvline(0, color="#626D76", linewidth=1)
        for y, model in enumerate(students):
            r = d["primary"][split, model, "seed_mean"]
            lo, hi = (float(r[f"delta_A_half_ci90_two_sided_{e}"]) for e in ("low", "high"))
            color = verdict_color[r["match_status"]]
            ax.hlines(y, lo, hi, color=color, linewidth=2)
            ax.plot(float(r["delta_A_half"]), y, "o", color=color, markersize=6)
        ax.set(title=split.upper(), yticks=range(len(students)),
               yticklabels=[LABEL[m] for m in students], xlim=(-.08, .04),
               xlabel="Student − Teacher A½ (pp)")
        ax.set_xticks([-.08, -.06, -.04, -.02, 0, .02, .04],
                      labels=["−8", "−6", "−4", "−2", "0", "+2", "+4"])
        ax.grid(axis="x", alpha=.18)
    for name, color in verdict_color.items():
        axes[0].plot([], [], "o-", color=color, label=name.replace("_", " "))
    axes[0].legend(loc="lower left", frameon=False, fontsize=8)
    fig.suptitle("Agreement with the Teacher · ΔA½ with paired 90% CIs; margin −2 pp",
                 fontweight="bold")
    save(fig, 3)

    def effect(ax, r, key, y, color, marker):
        lo, hi = interval(r)
        ax.hlines(y, lo, hi, color=color, linewidth=1.6)
        ax.plot(float(r[key]), y, color=color, marker=marker, markersize=5)

    fig, axes = plt.subplots(1, 5, figsize=(15, 3.8), sharex=True, sharey=True, layout="constrained")
    controls = ("strat-swapsize", "rand-swapsize", "text")
    for ax, metric in zip(axes, ("B_pos", "abs_B_pos", "F_flip", "A", COVERAGE)):
        ax.axvline(0, color="#69747C", linewidth=1, linestyle="--")
        for y, control in enumerate(controls):
            for split, color, marker, offset in zip(SPLITS, split_colors, ("o", "s", "^"), (.2, 0, -.2)):
                effect(ax, d["h3"][split, control, metric], "difference", y+offset, color, marker)
        ax.set(title=METRIC_LABEL[metric], yticks=range(3), yticklabels=[LABEL[c] for c in controls],
               ylim=(-.45, 2.45), xlim=(-.36, .13), xlabel="Difference (pp)")
        ax.set_xticks([-.3, -.2, -.1, 0, .1], labels=["−30", "−20", "−10", "0", "+10"])
        ax.grid(axis="x", alpha=.18)
    fig.suptitle("SwapFilter minus each control · paired 95% prompt-bootstrap CIs",
                 fontweight="bold")
    for split, color, marker in zip(SPLITS, split_colors, ("o", "s", "^")):
        axes[0].plot([], [], color=color, marker=marker, label=split.upper())
    axes[0].legend(loc="lower left", fontsize=8, frameon=False)
    save(fig, 4)

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.4), sharex=True, sharey=True, layout="constrained")
    for ax, metric in zip(axes, ("B_pos", "A")):
        ax.axvline(0, color="#69747C", linewidth=1, linestyle="--")
        for y, split in enumerate(reversed(SPLITS)):
            effect(ax, d["interactions"][split, metric], "interaction", y,
                   split_colors[SPLITS.index(split)], "o")
        ax.set(title=METRIC_LABEL[metric], yticks=range(3),
               yticklabels=[s.upper() for s in reversed(SPLITS)], ylim=(-.5, 2.5),
               xlim=(-.06, .06), xlabel="Low − High interaction (pp)")
        ax.set_xticks([-.06, -.03, 0, .03, .06], labels=["−6", "−3", "0", "+3", "+6"])
        ax.grid(axis="x", alpha=.18)
    fig.suptitle(f"Teacher confidence and the Soft-T{chosen} effect · paired 95% CIs",
                 fontweight="bold")
    save(fig, 5)


def paper(d, chosen):
    test = d["seed"]
    temp = ", ".join(f"T={t} {f(d['selection'][t,]['mean'])}" for t in ("1", "2", "4"))
    h2 = d["temp"]["test", f"soft-t{chosen}", "B_pos"]
    h2a = d["temp"]["test", f"soft-t{chosen}", "A"]
    i_b, i_a = (d["interactions"]["test", k] for k in ("B_pos", "A"))
    selected_effects = [d["temp"]["test", model, "B_pos"] for model in RECIPES[:3]]
    seed_signs = [sum(float(row[f"vs_text_difference_s{s}"]) < 0 for s in range(3))
                  for row in selected_effects]
    nonmonotonic = all(
        (float(d["temp"][s, "soft-t2", "B_pos"]["mean"]) -
         float(d["temp"][s, "soft-t1", "B_pos"]["mean"])) *
        (float(d["temp"][s, "soft-t4", "B_pos"]["mean"]) -
         float(d["temp"][s, "soft-t2", "B_pos"]["mean"])) < 0 for s in SPLITS)
    require(nonmonotonic and all(k < 3 for k in seed_signs),
            "Saved temperature data conflict with the expected narrative; review before publication")
    main = {(r["split"], r["recipe"]): r for r in d["primary"].values() if r["aggregation"] == "seed_mean"}
    below = {s: [LABEL[m] for m in MODELS[:-1] if main[s, m]["frontier_improvement"] == "True"]
             for s in SPLITS}
    verdicts = {s: {m: main[s, m]["match_status"] for m in MODELS[:-1]} for s in SPLITS}
    h3 = {s: h3_verdicts(d, s) for s in SPLITS}
    require(all(v[-1] == "matched" for s in SPLITS for v in h3[s])
            and below["test"] and below["val"] and not below["ood"]
            and all(v == "inconclusive" for v in verdicts["ood"].values()),
            "Saved verdicts conflict with the expected narrative; review before publication")
    metrics = lambda m, k: f(test["test", m, k]["mean"])
    post = [r for r in d["sensitivity"].values() if r["aggregation"] == "seed_mean"]
    def matched(variant, split, bias=False):
        field, status = ("matched_bias_status", "lower_bias_supported") if bias else ("match_status", "matched")
        return ", ".join(LABEL[r["recipe"]] for r in post
                         if r["variant"] == variant and r["split"] == split and r[field] == status) or "none"
    tie = [d["sensitivity"][s, "teacher_forced_ab", "text", "seed_mean"]["teacher_ab_exact_ties"] for s in SPLITS]
    counts = [d["raw"][s, "teacher", "0"]["greedy_n_pairs"].split(".")[0] for s in SPLITS]
    lines = [
        "# E3 results: Position bias across distillation recipes",
        "", "## 1. Experimental setup and evaluation protocol", "",
        "E3 compares three temperatures for soft distillation, SwapFilter, a size-matched random "
        "control, and a size- and difficulty-matched stratified control. The E1 Text students "
        "provide the full-pool hard-label baseline. Each student recipe has three training seeds. "
        "The Qwen2.5-7B-Instruct Teacher is a single reference. The students use the Qwen2.5-1.5B-Instruct base.",
        "",
        f"The frozen Arena Val and Test sets contain {counts[0]} and {counts[1]} pairs. MT-Bench OOD "
        f"contains {counts[2]} pairs and serves as supporting evidence. Each pair appears in both "
        "orders. Greedy verdicts define the primary evaluation. Signed B_pos measures first-minus-"
        "second selection imbalance within valid pairs, with ties contributing zero to the numerator. "
        "F_flip is secondary and measures choice reversals on pairs decisive in both orders. "
        "Agreement A measures agreement with decisive human labels. Decisive coverage is the fraction "
        "of all pairs with decisive predictions in both orders.",
        "", "## 2. Completeness and reproducibility", "",
        "All 54 E3 recipe–seed–split units and 12 E1 baseline units passed Step 1 checks. "
        "The 66 units aligned within split by pair, prompt, order, and human label. Step 5 "
        "cross-checks saved metrics and contrasts against the earlier tables. The figures use "
        "those checked values. [Recipe table](table1_recipe_comparison.md) · "
        "[Validation manifest](step5_validation.md)",
        "", "## 3. H2 — Soft temperature results", "",
        f"Mean Val Agreement was {temp}, so the predeclared maximum-agreement rule selected "
        f"**T*={chosen}**. On Test, Soft-T{chosen} minus Text gave Δ B_pos {ci(h2, 'vs_text_difference', 'vs_text_')} "
        f"and Δ A {ci(h2a, 'vs_text_difference', 'vs_text_')}. Brackets are paired 95% prompt-bootstrap CIs.",
        "",
        "Signed bias was nonmonotonic across the three temperatures on each split. "
        f"Test bias improvements versus Text were small and varied across training seeds. "
        f"The number of seeds with lower signed bias was {seed_signs[0]}/3, {seed_signs[1]}/3, "
        f"and {seed_signs[2]}/3 at T=1, T=2, and T=4, respectively. Test and OOD were held out of "
        "temperature selection. [Temperature table](table2_temperature.md) · "
        "[Bias figure](fig1_temperature_bias.png) · [Agreement figure](fig2_temperature_agreement.png)",
        "", "## 4. H2 — Teacher confidence interaction", "",
        "The frozen definition averages each pair's restricted Teacher probabilities in content "
        "space across orders, then takes the maximum. The saved Val thresholds were applied to all "
        "splits. The interaction is the Low-bin Soft-minus-Text effect minus the High-bin equivalent.",
        "",
        f"On Test, the B_pos interaction was {ci(i_b, 'interaction')} and the Agreement interaction "
        f"was {ci(i_a, 'interaction')}. The bias interval includes zero. The Test Agreement gain "
        "was smaller in Low than High for the saved seeds. Both OOD interaction intervals include "
        "zero, and the Val interaction is descriptive because Val selected T*. "
        "[Interaction figure](fig6_h2_confidence_interaction.png)",
        "", "## 5. H3 — SwapFilter and controls", "",
        f"On Test, SwapFilter had B_pos {metrics('swapfilter', 'B_pos')}, compared with "
        f"{metrics('text', 'B_pos')} for Text and {metrics('rand-swapsize', 'B_pos')} for Random Control. "
        "The paired contrasts show substantial bias reductions relative to both. The incremental "
        "advantage over Stratified Control was smaller.",
        "",
        md(["Test reference", "Δ signed B_pos [95% CI]", "Δ F_flip [95% CI]", "Δ A½ [95% CI]"],
           ((LABEL[r], *(ci(d["h3"]["test", r, m]) for m in ("B_pos", "F_flip", "A_half")))
            for r in ("text", "rand-swapsize", "strat-swapsize"))),
        "",
        "Matched agreement for SwapFilter against each control (Δ A½ with its paired 90% CI and the "
        "coverage difference):",
        "",
        md(["Split", "Reference", "Δ A½", "90% CI", "Δ coverage", "Verdict"],
           ((s.upper(), LABEL[ref], f(dA, True), f"[{f(lo, True)}, {f(hi, True)}]", f(gap, True), v)
            for s in SPLITS for ref, dA, lo, hi, gap, v in h3[s])),
        "",
        "SwapFilter is matched to every control on every split. The stratified control matches on "
        "content-aligned confidence and response-length gap. Content-aligned confidence decreases when "
        "two confident presentation orders favor different answers, so it partly encodes swap "
        "consistency. The within-order confidence control that separates the two is reported in "
        "`reports/e3_within_confidence_three_seed.md`. "
        "[Full filtering table](table3_filtering.md) · [Filtering effects figure](fig5_h3_filtering_effects.png)",
        "", "## 6. Matched agreement with the Teacher and frontier", "",
        "Agreement is scored as A½: a verdict picking the human winner scores 1, a TIE ½, any other "
        "verdict 0. A student is matched to the Teacher when the paired 90% interval of Δ A½ lies "
        "above −0.02 and its decisive coverage is at most 0.03 below the Teacher's; inferior when "
        "the interval lies below −0.02; otherwise inconclusive. A student is below the Teacher when "
        "it is matched and the paired 95% interval of Δ absolute B_pos lies below zero.",
        "",
        md(["Split", *(LABEL[m] for m in MODELS[:-1])],
           ((s.upper(), *(verdicts[s][m] for m in MODELS[:-1])) for s in SPLITS)),
        "",
        f"Below the Teacher on Test: {', '.join(below['test'])}. On Val: {', '.join(below['val'])}. "
        "On OOD no student is resolved: MT-Bench has 80 prompt clusters, and every interval contains "
        "the margin. "
        "[Matching table](table4_matched_agreement.md) · [Agreement figure](fig4_matched_agreement.png) · "
        "[Frontier figure](fig3_agreement_bias_frontier.png)",
        "", "## 7. Robustness checks", "",
        "The same rule is re-applied with the Teacher's ties neutralised in two ways (forced A/B "
        "choice; Teacher-decisive pairs only) and with bias measured as B_cond.",
        "",
        md(["Check", "Matched on Test", "Matched with lower bias on Test"],
           ((name, matched(variant, "test"), matched(variant, "test", True))
            for variant, name in VARIANTS.items())),
        "",
        f"Teacher forcing uses the saved within-order A/B argmax, with A used for exact ties. "
        f"The tie-break affected {tie[0]} Val, {tie[1]} Test, and {tie[2]} OOD presentations. "
        "The Teacher-decisive analysis holds the selected pair subset identical across models. "
        "B_cond excludes ties within valid pairs and divides first-minus-second counts by the "
        "decisive presentation count. [Robustness table](table5_robustness.md)",
        "", "## 8. Seed variability and statistical uncertainty", "",
        "Means and sample SDs describe three trained student runs. The single Teacher reference "
        "has no seed SD. Paired percentile intervals use 2,000 prompt-cluster draws shared across "
        "aligned models and observed seeds. They quantify prompt-sampling uncertainty conditional "
        "on those runs and do not automatically cover training-seed uncertainty. Intervals are "
        "per comparison without multiplicity adjustment.",
        "", "## 9. Limitations and interpretation", "",
        "The comparison uses one model family, one fixed prompting protocol, three student seeds, "
        "and one Teacher run. E1 run metadata omits backend, maximum model length, pair limit, "
        "bootstrap count, and the frozen-input hash; exact prediction alignment was verified. "
        "The H2 confidence bins use the content-space maximum after averaging the two orders' "
        "restricted Teacher probabilities.",
        "", "## 10. E3 conclusion", "",
        f"Val selected T={chosen}. Soft-temperature changes in Test position bias were modest and "
        "seed-dependent. SwapFilter reduced position bias and order inconsistency substantially versus "
        "Text and the size-matched random control at matched agreement, with smaller differences "
        f"versus the stratified control. Against the Teacher, {', '.join(below['test'])} matched its "
        "agreement with lower absolute bias on Test and Val; OOD was inconclusive.",
    ]
    return "\n".join(lines) + "\n"


TABLE_NAMES = ("table1_recipe_comparison", "table2_temperature", "table3_filtering",
               "table4_matched_agreement", "table5_robustness")


def build(root=HERE / "outputs", output=OUTPUT):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"{output} already exists; refusing to overwrite")
    data, hashes = load(root)
    chosen = validate(data)
    bundle = tables(data)
    report = paper(data, chosen)
    # Assemble everything in an isolated new directory before publishing.
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        stage = Path(directory) / "bundle"
        stage.mkdir()
        for stem, rows, formatted in zip(TABLE_NAMES, bundle, table_markdown(bundle, chosen), strict=True):
            with (stage / f"{stem}.csv").open("x", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            (stage / f"{stem}.md").write_text("\n\n".join(formatted) + "\n", encoding="utf-8")
        os.environ.setdefault("MPLCONFIGDIR", directory)
        figures(data, chosen, stage)
        (stage / "e3_results_report.md").write_text(report, encoding="utf-8")
        manifest = ["# Step 5 validation", "",
                    "All 66 aligned evaluation units passed the cross-checks. Seed summaries were "
                    "verified against saved point metrics. Temperature and filtering contrasts were "
                    "verified against Step 2. Confidence interactions were checked against bin "
                    "effects. Matched-agreement verdicts and robustness checks were checked against their "
                    "saved statistics. The bundle uses saved bootstrap intervals.", "",
                    f"Val-only selection: T*={chosen}. Table row counts: "
                    + ", ".join(str(len(rows)) for rows in bundle) + ".", "",
                    "## Figure inputs", "", md(["Figure", "Saved statistics"], FIGURES), "",
                    "Plot axes label rates as percentages and contrast differences as percentage "
                    "points. CSVs and Markdown tables use original fractional units. Temperature "
                    "and coverage bars are student sample SDs. Effect bars are paired 95% "
                    "prompt-bootstrap confidence intervals. Teacher has no error bar.", "",
                    "## Input SHA-256", "", md(["Source CSV", "SHA-256"], hashes.items())]
        (stage / "step5_validation.md").write_text("\n".join(manifest) + "\n", encoding="utf-8")
        # An exclusive directory creation prevents replacement even if another run races this one.
        output.mkdir()
        for artifact in sorted(stage.iterdir()):
            with (output / artifact.name).open("xb") as stream:
                stream.write(artifact.read_bytes())
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        chosen = build()
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.exit(2, f"Step 5 stopped: {exc}\n")
    print(f"Created Step 5 bundle at {OUTPUT}. Val-only T*={chosen}.")


if __name__ == "__main__":
    main()
