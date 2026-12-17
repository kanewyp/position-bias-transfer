"""E3 matched agreement against the Teacher (METRICS.md section 8) and three robustness checks."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from fractions import Fraction
import io
import math

import numpy as np

import step2_statistics as stats

step1 = stats.step1
core = stats.core
OUTPUT = stats.OUTPUT
STUDENTS = (*step1.CONDITIONS, "text")
PRIMARY = "primary"
ROBUSTNESS = ("teacher_forced_ab", "teacher_decisive_subset", "B_cond")
COVERAGE = "decisive_pair_coverage"
N_BOOT = 2000
POINT_METRICS = ("A", "A_half", "B_pos", "abs_B_pos", "F_flip", COVERAGE, "tie_rate", "invalid_rate")
PAIRED_METRICS = ("A", "A_half", "B_pos", "abs_B_pos", "F_flip", COVERAGE)
FILES = ("step4_matched_primary.csv", "step4_sensitivity.csv", "step4_frontier.csv",
         "step4_summary.md")


def classify(lower, upper, coverage_gap):
    """Agreement pass, coverage pass and the shared matched-agreement verdict."""
    if "" in (lower, upper) or not all(math.isfinite(float(x)) for x in (lower, upper, coverage_gap)):
        return None, None, "undefined"
    coverage_gap = coverage_gap if isinstance(coverage_gap, Fraction) else Fraction(str(coverage_gap))
    verdict = stats.metrics.matched_agreement(lower, upper, coverage_gap)
    return (lower > -stats.metrics.MATCH_MARGIN,
            coverage_gap >= -stats.metrics.MATCH_COVERAGE, verdict)


def forced_ab(frame):
    """Use saved within-presentation A/B scores. np.argmax gives A on exact ties."""
    columns = ["lp_a", "lp_b"]
    if any(column not in frame for column in columns):
        raise ValueError("Teacher predictions lack lp_a/lp_b")
    scores = frame[columns].to_numpy(dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError("Teacher A/B log-probabilities are missing or nonfinite")
    labels = [str(core.VERDICT_TO_SLOT[token]) for token in ("A", "B")]
    result = frame.assign(greedy_slot=np.asarray(labels)[scores.argmax(axis=1)])
    return stats.metrics.pair_table(result).sort_values("pair_id", ignore_index=True), int(
        (scores[:, 0] == scores[:, 1]).sum()
    )


def teacher_decisive(pairs):
    return pairs[["v_xy", "v_yx"]].isin(stats.metrics.DECISIVE).all(axis=1).to_numpy()


def conditional_counts(one):
    """Numerator and denominator for B_cond within the same valid pairs as B_pos."""
    scored = stats.metrics.metrics_from_pairs(one)
    if not math.isfinite(scored["B_pos"]):
        return 0.0, 0.0
    first, second = scored["first_rate"], scored["second_rate"]
    return 2 * (first - second), 2 * (first + second)


def conditional_totals(pairs, cluster_ids, n_clusters, cache):
    states = pairs[stats.STATE_COLUMNS]
    for index in states.drop_duplicates().index:
        row = states.loc[[index]]
        key = tuple(row.iloc[0])
        if key not in cache:
            cache[key] = conditional_counts(row)
    counts = np.array([cache[key] for key in states.itertuples(index=False, name=None)])
    by_cluster = np.zeros((n_clusters, 2))
    np.add.at(by_cluster, cluster_ids, counts)
    return by_cluster


def load_split(split, indices):
    inventory, alignment, saved = indices
    tables, reference = {}, None
    # Load Teacher first, then require exact pair and metadata agreement for every student.
    for condition in ("teacher", *STUDENTS):
        for seed in ((0,) if condition == "teacher" else stats.SEEDS):
            unit = step1.Unit("e1" if condition in ("teacher", "text") else "e3",
                              condition, seed, split)
            pairs = stats.load_pairs(unit, inventory[unit], stats.CACHE, False)
            mapped = stats.align_pairs(unit, pairs, reference, alignment[unit])
            if reference is None:
                reference = mapped
            stats.verify_saved(unit, pairs, saved[unit])
            tables[condition, seed] = pairs
    return tables


def forced_tables(split, tables, inventory):
    unit = step1.Unit("e1", "teacher", 0, split)
    path = stats.cache_path(unit, inventory[unit], "presentations.parquet", stats.CACHE, False)
    parquet = stats.pq.ParquetFile(path)
    missing = {"lp_a", "lp_b"} - set(parquet.schema_arrow.names)
    if missing:
        raise ValueError(f"{unit.prefix}/presentations.parquet lacks {sorted(missing)}")
    frame = parquet.read(columns=[*step1.KEYS, "lp_a", "lp_b"]).to_pandas()
    forced, ties = forced_ab(frame)
    original = tables["teacher", 0]
    if not forced[["pair_id", "prompt_id", "h"]].equals(original[["pair_id", "prompt_id", "h"]]):
        raise ValueError(f"{unit.prefix}: forced predictions do not align")
    return {**tables, ("teacher", 0): forced}, ties


def profile(tables, rng, n_boot, conditional=False):
    teacher = tables["teacher", 0]
    if teacher.empty:
        raise ValueError("Teacher-decisive subset has zero pairs")
    n_pairs = len(teacher)
    prompts, cluster_ids = np.unique(teacher["prompt_id"], return_inverse=True)
    shared_states, cond_states, points, totals = {}, {}, {}, []
    for run, pairs in tables.items():
        if not np.array_equal(teacher["pair_id"], pairs["pair_id"]):
            raise ValueError(f"{run}: pair IDs do not align")
        scored = stats.metrics.metrics_from_pairs(pairs)
        per_prompt = stats.cluster_totals(pairs, cluster_ids, len(prompts), shared_states)
        if conditional:
            counts = conditional_totals(pairs, cluster_ids, len(prompts), cond_states)
            num, den = counts.sum(axis=0)
            scored["B_pos"] = num / den if den else np.nan
            scored["abs_B_pos"] = abs(scored["B_pos"])
            per_prompt[:, [0, len(stats.PRIMITIVES)]] = counts
        points[run] = scored
        totals.append(per_prompt)
        expected = [scored[key] for key in stats.COMPARISON_METRICS]
        if not np.allclose(stats.evaluate_totals(per_prompt.sum(axis=0)), expected,
                           atol=1e-12, rtol=1e-12, equal_nan=True):
            raise ValueError(f"{run}: bootstrap counts disagree with point metrics")
    estimates = stats.bootstrap(totals, rng, n_boot)
    draws = {run: estimates[:, index] for index, run in enumerate(tables)}
    return points, draws, n_pairs, len(prompts)


def coverage_gap(student, teacher, seeds, n_pairs):
    # Coverage is an exact count ratio. This preserves the inclusive boundary without rounding.
    student_count = sum(round(student[s][COVERAGE] * n_pairs) for s in seeds)
    teacher_count = round(teacher[COVERAGE] * n_pairs)
    return Fraction(student_count, len(seeds) * n_pairs) - Fraction(teacher_count, n_pairs)


def comparison_rows(split, variant, prof, n_boot, seed, ties=""):
    points, draws, n_pairs, n_prompts = prof
    teacher = points["teacher", 0]
    for recipe in STUDENTS:
        student = {s: points[recipe, s] for s in stats.SEEDS}
        for aggregation, seeds in (("seed_mean", stats.SEEDS), *((f"s{s}", (s,)) for s in stats.SEEDS)):
            row = dict(split=split, recipe=recipe, aggregation=aggregation, variant=variant,
                       scope="PRIMARY" if variant == PRIMARY else "ROBUSTNESS",
                       position_bias_metric="B_cond" if variant == "B_cond" else "B_pos",
                       n_student_seeds=len(seeds), n_pairs=n_pairs, n_prompt_clusters=n_prompts,
                       n_boot=n_boot, rng_seed=seed, teacher_ab_exact_ties=ties, issue="")
            sampled = np.mean([draws[recipe, s] for s in seeds], axis=0) - draws["teacher", 0]
            gap = coverage_gap(student, teacher, seeds, n_pairs)
            for metric in POINT_METRICS:
                name = metric.replace("B_pos", "B_cond") if variant == "B_cond" else metric
                values = np.array([student[s][metric] for s in seeds])
                seed_summary = stats.summarize_seeds(values)
                row[f"student_{name}"] = seed_summary["mean"]
                row[f"student_{name}_seed_sd"] = seed_summary["sample_sd"]
                row[f"teacher_{name}"] = stats.scalar(teacher[metric])
                difference = values.mean() - teacher[metric]
                if metric == COVERAGE:
                    difference = float(gap)
                row[f"delta_{name}"] = stats.scalar(difference)
                if metric in PAIRED_METRICS:
                    column = stats.COMPARISON_METRICS.index(metric)
                    ci = stats.summarize_bootstrap(sampled[:, column], difference)
                    for field in ("ci95_low", "ci95_high", "undefined_replicates", "status"):
                        row[f"delta_{name}_{field}"] = ci[field]
                    if metric == "A_half":
                        row["delta_A_half_ci90_two_sided_low"] = ci["ci90_two_sided_low"]
                        row["delta_A_half_ci90_two_sided_high"] = ci["ci90_two_sided_high"]
            agreement, coverage, match = classify(row["delta_A_half_ci90_two_sided_low"],
                                                  row["delta_A_half_ci90_two_sided_high"], gap)
            bias_name = "abs_B_cond" if variant == "B_cond" else "abs_B_pos"
            upper = row[f"delta_{bias_name}_ci95_high"]
            if match == "matched":
                bias = "undefined" if upper == "" else (
                    "lower_bias_supported" if upper < 0 and row[f"delta_{bias_name}"] < 0
                    else "lower_bias_not_supported"
                )
            else:
                bias = "undefined" if match == "undefined" else "not_eligible"
            row.update(agreement_pass=agreement, coverage_pass=coverage, match_status=match,
                       matched_bias_status=bias,
                       frontier_improvement=(bias == "lower_bias_supported")
                       if variant == PRIMARY else "")
            yield row


def blocked_rows(split, variant, issue):
    for condition in STUDENTS:
        for aggregation in ("seed_mean", "s0", "s1", "s2"):
            yield dict(split=split, recipe=condition, aggregation=aggregation, variant=variant,
                       scope="PRIMARY" if variant == PRIMARY else "ROBUSTNESS", match_status="blocked",
                       matched_bias_status="blocked", issue=str(issue))


def analyze(n_boot, seed):
    primary, sensitivity = [], []
    streams = np.random.SeedSequence(seed).spawn(len(step1.SPLITS))
    try:
        indices = stats.step1_inputs(OUTPUT)
        input_error = None
    except (ValueError, OSError, KeyError) as exc:
        input_error = exc
    for split, stream in zip(step1.SPLITS, streams):
        def rng():
            return np.random.default_rng(stream)

        try:
            if input_error is not None:
                raise input_error
            tables = load_split(split, indices)
            full = profile(tables, rng(), n_boot)
        except (ValueError, OSError, KeyError) as exc:
            primary.extend(blocked_rows(split, PRIMARY, exc))
            for variant in ROBUSTNESS:
                sensitivity.extend(blocked_rows(split, variant, exc))
            continue
        primary.extend(comparison_rows(split, PRIMARY, full, n_boot, seed))
        for variant in ROBUSTNESS:
            try:
                ties = ""
                if variant == "teacher_forced_ab":
                    changed, ties = forced_tables(split, tables, indices[0])
                elif variant == "teacher_decisive_subset":
                    mask = teacher_decisive(tables["teacher", 0])
                    changed = {run: pairs.loc[mask] for run, pairs in tables.items()}
                else:
                    changed = tables
                prof = profile(changed, rng(), n_boot, conditional=variant == "B_cond")
                sensitivity.extend(comparison_rows(split, variant, prof, n_boot, seed, ties))
            except (ValueError, OSError, KeyError) as exc:
                sensitivity.extend(blocked_rows(split, variant, exc))
    return primary, sensitivity


def frontier(primary):
    rows = []
    for split in step1.SPLITS:
        split_rows = [r for r in primary if r["split"] == split]
        teacher = split_rows[0]
        group = [dict(split=split, condition="teacher", aggregation="single_reference",
                      A=teacher.get("teacher_A", ""), abs_B_pos=teacher.get("teacher_abs_B_pos", ""),
                      coverage=teacher.get(f"teacher_{COVERAGE}", ""), match_status="reference",
                      frontier_improvement="", issue=teacher["issue"])]
        for row in split_rows:
            group.append(dict(split=split, condition=row["recipe"], aggregation=row["aggregation"],
                              A=row.get("student_A", ""), abs_B_pos=row.get("student_abs_B_pos", ""),
                              coverage=row.get(f"student_{COVERAGE}", ""),
                              match_status=row["match_status"],
                              frontier_improvement=row.get("frontier_improvement", ""),
                              issue=row["issue"]))
        points = [row for row in group if row["aggregation"] in ("seed_mean", "single_reference")]
        complete = all(row["A"] != "" and row["abs_B_pos"] != "" for row in points)
        for row in group:
            row["analysis_scope"] = "supporting_ood" if split == "ood" else split
            row["descriptive_nondominated"] = ""
            if complete and row in points:
                row["descriptive_nondominated"] = not any(
                    other["A"] >= row["A"] and other["abs_B_pos"] <= row["abs_B_pos"]
                    and (other["A"] > row["A"] or other["abs_B_pos"] < row["abs_B_pos"])
                    for other in points
                )
        rows.extend(group)
    return rows


def fmt(value, signed=True):
    return "—" if value == "" else format(value, "+.4f" if signed else ".4f")


def summary(primary, sensitivity, positions, n_boot, seed):
    lines = ["# E3 Step 4 matched agreement with the Teacher", "",
             f"{n_boot:,} paired prompt-cluster draws per split and analysis. RNG seed {seed}. "
             "Seed means weight seeds 0–2 equally against a single Teacher reference. "
             "Bootstrap intervals describe prompt-sampling uncertainty conditional on the saved "
             "runs. Sample SDs describe variability across those runs.", "",
             "## Matched agreement and frontier", "",
             "Agreement is A½ (a TIE verdict scores ½). A student is matched when the 5th percentile "
             "of the paired student-minus-Teacher ΔA½ exceeds −0.02 and its decisive-pair coverage "
             "is at most 0.03 below the Teacher's; inferior when the 95th percentile is below −0.02; "
             "otherwise inconclusive. A frontier improvement requires a match and a paired 95% "
             "absolute-bias interval entirely below zero.", "",
             "| Split | Student | Δ A½ | 90% CI | Δ Coverage | Verdict | Frontier improvement |",
             "| --- | --- | ---: | --- | ---: | --- | --- |"]
    for row in primary:
        if row["aggregation"] != "seed_mean":
            continue
        frontier_flag = row.get("frontier_improvement", "")
        verdict = "yes" if frontier_flag is True else "no" if frontier_flag is False else "—"
        lines.append(f"| {row['split']} | {row['recipe']} | {fmt(row.get('delta_A_half', ''))} | "
                     f"[{fmt(row.get('delta_A_half_ci90_two_sided_low', ''))}, "
                     f"{fmt(row.get('delta_A_half_ci90_two_sided_high', ''))}] | "
                     f"{fmt(row.get(f'delta_{COVERAGE}', ''))} | {row['match_status']} | {verdict} |")
    lines += ["", "## Robustness checks", "",
              "| Split | Check | Matched E3 recipes | Matched E3 with lower bias supported | Text |",
              "| --- | --- | --- | --- | --- |"]
    for split in step1.SPLITS:
        for variant in ROBUSTNESS:
            rows = [r for r in sensitivity if r["split"] == split and r["variant"] == variant
                    and r["aggregation"] == "seed_mean"]
            matched = [r["recipe"] for r in rows if r["recipe"] != "text"
                       and r["match_status"] == "matched"]
            supported = [r["recipe"] for r in rows if r["recipe"] != "text"
                         and r["matched_bias_status"] == "lower_bias_supported"]
            unavailable = sorted({r["match_status"] for r in rows if r["match_status"] in
                                  ("blocked", "undefined")})
            fallback = ", ".join(unavailable) or "None"
            text = next(r["match_status"] for r in rows if r["recipe"] == "text")
            lines.append(f"| {split} | {variant} | {', '.join(matched) or fallback} | "
                         f"{', '.join(supported) or fallback} | {text} |")
    lines += ["",
              "- Forced A/B reconstructs Teacher verdicts from the saved per-presentation "
              "log-probabilities, so the Teacher never ties. Exact ties choose A by first argmax. "
              "Student verdicts stay greedy.",
              "- The Teacher-decisive subset uses original greedy Teacher predictions to "
              "select pairs decisive in both orders. All models use precisely that subset.",
              "- B_cond excludes ties within valid pairs. A pair with either INVALID order "
              "is excluded, as in B_pos. The denominator is the first plus second "
              "presentation count in those valid pairs.", ""]
    for split in step1.SPLITS:
        forced = next(r for r in sensitivity if r["split"] == split
                      and r["variant"] == "teacher_forced_ab")
        subset = next(r for r in sensitivity if r["split"] == split
                      and r["variant"] == "teacher_decisive_subset")
        if "n_pairs" in forced:
            lines.append(f"- {split} forced A/B used {forced['teacher_ab_exact_ties']} exact "
                         "A/B score ties.")
        if "n_pairs" in subset:
            lines.append(f"- {split} Teacher-decisive subset retained {subset['n_pairs']:,} "
                         f"pairs across {subset['n_prompt_clusters']:,} prompts.")
    issues = sorted({r["issue"] for r in primary + sensitivity if r["issue"]})
    undefined = [(r["split"], r["recipe"], r["aggregation"], r["variant"], key)
                 for r in primary + sensitivity for key, value in r.items()
                 if key.startswith("delta_") and key.endswith("_status") and value != "ok"]
    lines += ["", "## Descriptive frontier and limitations", ""]
    for split in step1.SPLITS:
        members = [r["condition"] for r in positions if r["split"] == split
                   and r["descriptive_nondominated"] is True]
        lines.append(f"- {split} pointwise nondominated recipes or references: "
                     f"{', '.join(members) or 'unavailable'}.")
    lines += ["", "Descriptive positions compare point estimates for agreement and mean per-seed "
              "absolute bias. Verdicts come from the matched-agreement table. "
              "Student seed rows are retained for inspection. OOD is supporting evidence. "
              "Intervals are per comparison without multiplicity adjustment. No Test-based "
              "selection was made.",
              "", f"Unavailable input issues: {len(issues)}. Undefined paired statistics: "
              f"{len(undefined)}."]
    for issue in issues:
        lines.append(f"- {issue}")
    if undefined:
        lines.append("- Undefined intervals are blank and flagged in the CSVs.")
    return "\n".join(lines) + "\n"


BASE_FIELDS = ["split", "recipe", "aggregation", "variant", "scope", "position_bias_metric",
               "n_student_seeds", "n_pairs", "n_prompt_clusters", "n_boot", "rng_seed",
               "teacher_ab_exact_ties", "agreement_pass", "coverage_pass", "match_status",
               "matched_bias_status", "frontier_improvement", "issue",
               "delta_A_half_ci90_two_sided_low", "delta_A_half_ci90_two_sided_high"]
FRONTIER_FIELDS = ["split", "condition", "aggregation", "analysis_scope", "A", "abs_B_pos",
                   "coverage", "descriptive_nondominated", "match_status",
                   "frontier_improvement", "issue"]


def table_fields(conditional=False):
    fields = BASE_FIELDS.copy()
    metrics = (*POINT_METRICS, "B_cond", "abs_B_cond") if conditional else POINT_METRICS
    paired = (*PAIRED_METRICS, "B_cond", "abs_B_cond") if conditional else PAIRED_METRICS
    for metric in metrics:
        fields.extend([f"student_{metric}", f"student_{metric}_seed_sd", f"teacher_{metric}",
                       f"delta_{metric}"])
        if metric in paired:
            fields.extend(f"delta_{metric}_{key}" for key in
                          ("ci95_low", "ci95_high", "undefined_replicates", "status"))
    return fields


def csv_text(rows, fields):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fields)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def same_text(saved, expected):
    """Byte equality up to line endings."""
    return saved.replace(b"\r\n", b"\n") == expected.replace(b"\r\n", b"\n")


def render(n_boot, seed):
    primary, sensitivity = analyze(n_boot, seed)
    positions = frontier(primary)
    return dict(zip(FILES, (
        csv_text(primary, table_fields()),
        csv_text(sensitivity, table_fields(conditional=True)),
        csv_text(positions, FRONTIER_FIELDS),
        summary(primary, sensitivity, positions, n_boot, seed),
    ), strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--check", action="store_true",
                        help="recompute and compare existing Step 4 files without writing")
    args = parser.parse_args()
    if args.n_boot < 1 or args.seed < 0:
        parser.error("--n-boot must be positive and --seed must be nonnegative")
    if not args.check and any((OUTPUT / name).exists() for name in FILES):
        parser.error("a Step 4 output already exists; use --check for a read-only rerun")
    results = render(args.n_boot, args.seed)
    for name, content in results.items():
        path = OUTPUT / name
        payload = content.encode("utf-8")
        if args.check:
            # Git checks these files out with LF (.gitattributes); csv writes CRLF.
            if not path.is_file() or not same_text(path.read_bytes(), payload):
                parser.exit(1, f"Step 4 content differs or is missing: {path}\n")
        else:
            with path.open("xb") as file:
                file.write(payload)
    print(f"{'Verified' if args.check else 'Created'} {len(results)} Step 4 files.")


if __name__ == "__main__":
    main()
