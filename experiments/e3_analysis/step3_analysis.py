"""H2 temperature selection and confidence interactions, plus saved H3 contrasts."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
import subprocess
import tempfile
import types

import numpy as np

import step2_statistics as stats

step1 = stats.step1
OUTPUT = stats.OUTPUT
CONF_URI = f"{step1.BUCKET}/data/teacher_v1/conf_bins.json"
CONF_CACHE = stats.CACHE / "h2_conf_bins_frozen.json"
CONF_COMMIT = "41d347fd68feca7b9db5339b9c5ad732a8b196ce"
CONF_MODULE = "experiments/kc-e3/confidence.py"  # path inside CONF_COMMIT (pre-rename name)
CONF_RULE = "low if conf < c1; mid if c1 <= conf < c2; high if conf >= c2"
CONF_DEFINITION = (
    "T=1 restricted softmax over lp_a/lp_b/lp_c per presentation; mapped to content "
    "with posbias.core.to_content; averaged over XY and YX; conf = max(pX, pY, pTIE) "
    "(BUILD_GUIDE §11.3)"
)
TEMPERATURES = (1, 2, 4)
TREND_METRICS = ("A", "B_pos", "F_flip", "decisive_pair_coverage")
BINS = ("low", "mid", "high")
H3_REFERENCES = ("text", "rand-swapsize", "strat-swapsize")
INTERACTION_METRICS = ("B_pos", "A")
SEED_FIELDS = ["n_seeds", "s0", "s1", "s2", "mean", "sample_sd"]
PAIRED_FIELDS = [
    "difference", "difference_s0", "difference_s1", "difference_s2",
    "difference_seed_sd", "ci95_low", "ci95_high", "valid_replicates", "undefined_replicates",
]


def read_index(path, fields):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = {}
        for row in csv.DictReader(stream):
            key = tuple(row[field] for field in fields)
            if key in rows:
                raise ValueError(f"{path.name}: duplicate {key}")
            rows[key] = row
    return rows


def read_independent(path, fields):
    try:
        return read_index(path, fields), ""
    except (OSError, ValueError, KeyError) as exc:
        return {}, f"{path.name}: {exc}"


def select_temperature(seed_rows):
    """Return T* using only the validated three-seed agreement means on Val."""
    candidates = {}
    for temp in TEMPERATURES:
        row = seed_rows.get(("val", f"soft-t{temp}", "A"), {})
        if row.get("status") != "ok" or row.get("n_seeds") != "3":
            raise ValueError(f"seed_summary.csv: missing or undefined three-seed Val A for soft-t{temp}")
        value = float(row["mean"])
        seeds = [float(row[f"s{seed}"]) for seed in stats.SEEDS]
        if not np.isfinite(value) or not np.isclose(value, np.mean(seeds), atol=1e-12, rtol=1e-12):
            raise ValueError(f"seed_summary.csv: inconsistent Val A for soft-t{temp}")
        candidates[temp] = value
    return min(candidates, key=lambda temp: (-candidates[temp], temp))


def selection_rows(seeds, selected, issue):
    for temp in TEMPERATURES:
        row = seeds.get(("val", f"soft-t{temp}", "A"), {})
        yield dict(temperature=temp, split="val", metric="A", selected=temp == selected,
                   selected_temperature=selected or "", status="complete" if selected else "blocked",
                   rule="Highest mean Val A across seeds 0-2; exact ties favor smaller T",
                   issue=issue, **{key: row.get(key, "") for key in SEED_FIELDS})


def paired_record(paired, key, issue):
    row = paired.get(key)
    if row is None or any(field not in row for field in ("status", *PAIRED_FIELDS)):
        return dict(status="blocked", issue=issue or f"paired_comparisons.csv: missing {key}")
    status = "complete" if row["status"] == "ok" else "blocked"
    return dict(status=status, issue="" if status == "complete" else row["status"],
                **{field: row[field] for field in PAIRED_FIELDS})


def temperature_rows(seeds, paired, selected, seed_issue, paired_issue):
    for split in step1.SPLITS:
        for temp in TEMPERATURES:
            condition = f"soft-t{temp}"
            for metric in TREND_METRICS:
                key = split, condition, metric
                point = seeds.get(key, {})
                comparison = paired_record(paired, (split, condition, "text", metric), paired_issue)
                complete = point.get("status") == "ok"
                yield dict(split=split, temperature=temp, condition=condition, selected=temp == selected,
                           metric=metric, status="complete" if complete else "blocked",
                           issue="" if complete else seed_issue or f"seed_summary.csv: unavailable {key}",
                           **{field: point.get(field, "") for field in SEED_FIELDS},
                           **{f"vs_text_{field}": value for field, value in comparison.items()})


def h3_rows(paired, issue=""):
    for split in step1.SPLITS:
        for control in H3_REFERENCES:
            for metric in stats.COMPARISON_METRICS:
                key = split, "swapfilter", control, metric
                yield dict(split=split, left="swapfilter", right=control, metric=metric,
                           **paired_record(paired, key, issue))


def frozen_implementation():
    """Load the exact tracked source associated with the frozen threshold artifact."""
    spec = f"{CONF_COMMIT}:{CONF_MODULE}"
    found = subprocess.run(["git", "show", spec], cwd=step1.HERE, capture_output=True, check=False)
    if found.returncode:
        raise ValueError(f"missing pinned confidence implementation {spec}")
    module = types.ModuleType("frozen_e3_confidence")
    exec(compile(found.stdout, spec, "exec"), module.__dict__)
    return module, hashlib.sha256(found.stdout).hexdigest()


def load_thresholds(path):
    if not path.is_file():
        raise ValueError(f"missing frozen confidence artifact {path.name}; source {CONF_URI}")
    metadata = step1.read_json(path)
    fit_on = step1.Unit("e1", "teacher", 0, "val").prefix + "/presentations.parquet"
    expected = dict(definition=CONF_DEFINITION, rule=CONF_RULE, fit_on=fit_on,
                    prompt_version=stats.core.PROMPT_VERSION, git_sha=CONF_COMMIT)
    for key, want in expected.items():
        if metadata.get(key) != want:
            raise ValueError(f"{path.name}: missing or ambiguous frozen {key} metadata")
    cuts = metadata.get("cut_points")
    if (not isinstance(cuts, list) or len(cuts) != 2
            or not all(type(c) in (int, float) and np.isfinite(c) for c in cuts)
            or not 1 / 3 <= cuts[0] < cuts[1] <= 1):
        raise ValueError(f"{path.name}: missing or invalid frozen cut_points")
    return metadata


def verify_bins(confidence, metadata, split, implementation):
    confidence = np.asarray(confidence, dtype=float)
    if not np.isfinite(confidence).all():
        raise ValueError(f"{split}: nonfinite teacher confidence")
    # Always assign using the saved thresholds. Only Val can verify the fitted quantiles.
    cuts = metadata["cut_points"]
    bins = implementation.assign_bins(confidence, cuts)
    counts = {name: int(np.count_nonzero(bins == name)) for name in BINS}
    if split == "val":
        if not np.allclose(implementation.fit_tercile_cuts(confidence), cuts, atol=1e-12, rtol=0):
            raise ValueError("Teacher Val confidence quantiles disagree with the frozen cut points")
        if metadata.get("n_val_pairs") != len(bins) or metadata.get("val_bin_counts") != counts:
            raise ValueError("Teacher Val predictions disagree with frozen confidence bin counts")
    elif split == "test" and "test_bin_counts_under_val_cuts" in metadata:
        if metadata["test_bin_counts_under_val_cuts"] != counts:
            raise ValueError("Teacher Test predictions disagree with the recorded counts under Val cuts")
    return bins


def pair_inputs(unit, cache, indices, reference=None):
    key = unit.experiment, unit.condition, str(unit.seed), unit.split
    inventory, alignment, saved = indices
    if key not in inventory or key not in alignment or key not in saved:
        raise ValueError(f"Step 1 has no inventory, alignment or metric row for {unit.prefix}")
    row, aligned, point = inventory[key], alignment[key], saved[key]
    if row["status"] != "complete" or point["unit_status"] != "complete":
        raise ValueError(f"Step 1 reports incomplete inputs for {unit.prefix}")
    if aligned["prediction_status"] != "valid" or aligned["pair_alignment"] != "aligned":
        raise ValueError(f"Step 1 reports invalid or misaligned predictions for {unit.prefix}")
    if aligned["settings_status"] != "same" and not (
        unit.experiment == "e1" and aligned["settings_status"] == "partial"
    ):
        raise ValueError(f"Step 1 reports incompatible settings for {unit.prefix}")
    pairs = stats.load_pairs(unit, row, cache, False)
    mapped = stats.align_pairs(unit, pairs, reference, aligned)
    stats.verify_saved(unit, pairs, point)
    return pairs, mapped, row


def interaction(soft_low, text_low, soft_high, text_high):
    return (soft_low - text_low) - (soft_high - text_high)


def prompt_totals(pairs, prompt_ids, count, mask, states):
    if not np.any(mask):
        return np.zeros((count, 2 * len(stats.PRIMITIVES)))
    return stats.cluster_totals(pairs.loc[mask], prompt_ids[mask], count, states)


def teacher_bins(cache, split, implementation, metadata, indices):
    teacher = step1.Unit("e1", "teacher", 0, split)
    reference, mapping, row = pair_inputs(teacher, cache, indices)
    prediction = stats.cache_path(teacher, row, "presentations.parquet", cache, False)
    confidence = implementation.teacher_confidence(stats.pq.read_table(prediction, columns=[
        "pair_id", "prompt_id", "order", "constrained_slot", "lp_a", "lp_b", "lp_c",
    ]).to_pandas()).set_index("pair_id")
    ids = reference["pair_id"].to_numpy()
    if (not confidence.index.is_unique or set(confidence.index) != set(ids)
            or not np.array_equal(confidence.loc[ids, "prompt_id"], reference["prompt_id"])):
        raise ValueError(f"{teacher.prefix}: confidence scores do not match evaluated pairs/prompts")
    bins = verify_bins(confidence.loc[ids, "conf"], metadata, split, implementation)
    prompts, cluster_ids = np.unique(reference["prompt_id"], return_inverse=True)
    return ids, mapping, bins, len(prompts), cluster_ids


def split_confidence(cache, split, selected, teacher, indices, rng, n_boot):
    ids, mapping, bins, n_prompts, cluster_ids = teacher
    student = f"soft-t{selected}"
    tables, totals, points, states, block_index = [], [], {}, {}, {}
    for condition, experiment in ((student, "e3"), ("text", "e1")):
        for seed in stats.SEEDS:
            unit = step1.Unit(experiment, condition, seed, split)
            pairs, _, _ = pair_inputs(unit, cache, indices, mapping)
            if not np.array_equal(pairs["pair_id"].to_numpy(), ids):
                raise ValueError(f"{unit.prefix}: pair order differs from Teacher")
            for name in BINS:
                mask = bins == name
                values = stats.metrics.metrics_from_pairs(pairs.loc[mask])
                points[condition, seed, name] = values
                if name != "mid":
                    block_index[condition, seed, name] = len(totals)
                    totals.append(prompt_totals(pairs, cluster_ids, n_prompts, mask, states))
    for name in BINS:
        mask = bins == name
        for condition in (student, "text"):
            for metric in stats.SEED_METRICS:
                values = [points[condition, seed, name][metric] for seed in stats.SEEDS]
                tables.append(dict(split=split, temperature=selected, bin=name, condition=condition,
                                   metric=metric, n_pairs=int(mask.sum()),
                                   n_prompt_clusters=len(np.unique(cluster_ids[mask])),
                                   **{f"s{seed}": stats.scalar(value)
                                      for seed, value in zip(stats.SEEDS, values)},
                                   **stats.summarize_seeds(values), issue=""))
    draws = stats.bootstrap(totals, rng, n_boot)
    coverage = stats.COMPARISON_METRICS.index("decisive_pair_coverage")
    empty = {name: int(np.count_nonzero(~np.isfinite(
        draws[:, block_index[student, 0, name], coverage]
    ))) for name in ("low", "high")}
    interactions = []
    for metric in INTERACTION_METRICS:
        col = stats.COMPARISON_METRICS.index(metric)
        keys = [(condition, seed, name) for name in ("low", "high")
                for condition in (student, "text") for seed in stats.SEEDS]
        point = np.array([points[key][metric] for key in keys]).reshape(4, len(stats.SEEDS))
        sampled = draws[:, [block_index[key] for key in keys], col].reshape(n_boot, 4, len(stats.SEEDS))
        by_seed = interaction(*point)
        delta = by_seed.mean()
        per_draw = interaction(*sampled.transpose(1, 0, 2)).mean(axis=1)
        result = stats.summarize_bootstrap(per_draw, delta)
        interactions.append(dict(
            split=split, temperature=selected, metric=metric, n_boot=n_boot,
            low_effect=stats.scalar((point[0] - point[1]).mean()),
            high_effect=stats.scalar((point[2] - point[3]).mean()),
            interaction=stats.scalar(delta),
            **{f"interaction_s{seed}": stats.scalar(value) for seed, value in zip(stats.SEEDS, by_seed)},
            interaction_seed_sd=stats.summarize_seeds(by_seed)["sample_sd"],
            empty_low_replicates=empty["low"], empty_high_replicates=empty["high"],
            **{k: result[k] for k in ("status", "ci95_low", "ci95_high", "valid_replicates",
                                      "undefined_replicates")}, issue="",
        ))
    return tables, interactions


def confidence_analysis(output, cache, threshold_path, selected, selection_issue, n_boot, seed):
    bins, interactions, provenance = [], [], {}
    streams = np.random.SeedSequence(seed).spawn(len(step1.SPLITS))
    try:
        if not selected:
            raise ValueError(selection_issue)
        metadata = load_thresholds(threshold_path)
        implementation, implementation_sha = frozen_implementation()
        provenance = dict(cut_low=metadata["cut_points"][0], cut_high=metadata["cut_points"][1],
                          confidence_commit=CONF_COMMIT, implementation_sha256=implementation_sha,
                          confidence_artifact=CONF_URI, metadata_sha256=step1.sha256(threshold_path))
        keys = ("experiment", "condition", "seed", "split")
        inventory = read_index(output / "completeness.csv", keys)
        inventory.update(read_index(output / "baseline_inventory.csv", keys))
        indices = (inventory, read_index(output / "alignment_summary.csv", keys),
                   read_index(output / "metrics_long.csv", keys))
        val_teacher = teacher_bins(cache, "val", implementation, metadata, indices)
        common_issue = ""
    except (ValueError, KeyError, OSError) as exc:
        common_issue = str(exc)
    for split, stream in zip(step1.SPLITS, streams):
        issue = common_issue
        if not issue:
            try:
                teacher = (val_teacher if split == "val" else
                           teacher_bins(cache, split, implementation, metadata, indices))
                split_bins, split_interactions = split_confidence(
                    cache, split, selected, teacher, indices, np.random.default_rng(stream), n_boot)
                bins.extend(dict(**row, **provenance) for row in split_bins)
                interactions.extend(dict(**row, **provenance, rng_seed=seed)
                                    for row in split_interactions)
                continue
            except (ValueError, KeyError, OSError) as exc:
                issue = str(exc)
        bins.append(dict(split=split, temperature=selected or "", status="blocked",
                         issue=issue, **provenance))
        interactions.extend(dict(split=split, temperature=selected or "", metric=metric,
                                 n_boot=n_boot, rng_seed=seed, status="blocked", issue=issue,
                                 **provenance) for metric in INTERACTION_METRICS)
    return bins, interactions, provenance


def fixed(value):
    return f"{float(value):+.4f}" if value != "" else "—"


def sd(value):
    return f"{float(value):.4f}" if value != "" else "—"


def with_ci(row, field):
    return (f"{fixed(row[field])} [{fixed(row['ci95_low'])}, {fixed(row['ci95_high'])}]"
            if row.get("ci95_low", "") != "" else row["status"])


def trend(values):
    differences = np.diff(values)
    if np.all(differences == 0):
        return "flat"
    if np.all(differences >= 0):
        return "increases"
    if np.all(differences <= 0):
        return "decreases"
    return "nonmonotonic"


def summary(selection, temperatures, bins, interactions, h3, provenance, n_boot, seed):
    chosen = next((row for row in selection if row["selected"]), None)
    lines = ["# E3 Step 3 — H2 and H3", "", "## H2 temperature selection", ""]
    if chosen:
        lines.append(f"**T* = {chosen['temperature']}**, selected by mean Val agreement across three "
                     "seeds. Exact ties favor the smaller temperature.")
    else:
        lines.append(f"**Blocked.** {selection[0]['issue']}")
    lines += ["", "| Temperature | Val A mean | Seed SD |", "| ---: | ---: | ---: |"]
    for row in selection:
        lines.append(f"| {row['temperature']} | {fixed(row['mean'])} | {sd(row['sample_sd'])} |")
    lines += ["", "### Temperature response", "",
              "Entries are seed means ± sample SD in T=1, 2, 4 order. Test and OOD are descriptive.",
              "", "| Split | Metric | T=1 | T=2 | T=4 | Trend |",
              "| --- | --- | ---: | ---: | ---: | --- |"]
    for split in step1.SPLITS:
        for metric in TREND_METRICS:
            rows = [r for r in temperatures if (r["split"], r["metric"]) == (split, metric)]
            cells = [f"{fixed(r['mean'])} ± {sd(r['sample_sd'])}" if r["status"] == "complete"
                     else r["status"] for r in rows]
            direction = trend([float(r["mean"]) for r in rows]) if all(
                r["status"] == "complete" for r in rows) else "blocked"
            lines.append(f"| {split} | {metric} | " + " | ".join(cells) + f" | {direction} |")
    lines += ["", "## H2 confidence interactions", "",
              "BUILD_GUIDE §11.3 and PROJECT_GUIDE specify the maximum after content-space "
              "averaging. The shorter wording in decisions.md can also be read as averaging "
              "within-order maxima. The pinned builder and frozen artifact implement the former.",
              ""]
    if provenance:
        lines.append(f"Saved Val cut points are {provenance['cut_low']:.16f} and "
                     f"{provenance['cut_high']:.16f}, from `{CONF_URI}`.")
    lines += ["", f"Intervals use {n_boot:,} paired prompt-cluster draws per split with RNG seed "
              f"{seed}. A draw is shared across bins, seeds and both recipes. Seed SDs are "
              "descriptive. Val also served for temperature selection and threshold verification.",
              "", "| Split | Metric | Low effect | High effect | Low − High [95% CI] | "
              "Seed SD | Undefined draws |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in interactions:
        lines.append(f"| {row['split']} | {row['metric']} | {fixed(row.get('low_effect', ''))} | "
                     f"{fixed(row.get('high_effect', ''))} | {with_ci(row, 'interaction')} | "
                     f"{sd(row.get('interaction_seed_sd', ''))} | "
                     f"{row.get('undefined_replicates', '—')} |")
    for issue in dict.fromkeys(row["issue"] for row in interactions if row["issue"]):
        lines.append(f"- **Blocked input.** {issue}")
    if any(row["status"] == "ok" for row in bins):
        lines += ["", "Bin-level means and seed SDs are in h2_confidence_bins.csv.", "",
                  "| Split | Low pairs | Mid pairs | High pairs |",
                  "| --- | ---: | ---: | ---: |"]
        for split in step1.SPLITS:
            counts = {row["bin"]: row["n_pairs"] for row in bins
                      if row["split"] == split and "bin" in row}
            lines.append(f"| {split} | " + " | ".join(
                str(counts.get(name, "—")) for name in BINS) + " |")
        lines.append("")
    test = {row["metric"]: row for row in interactions if row["split"] == "test"}
    if all(test[k]["status"] == "ok" for k in INTERACTION_METRICS):
        for metric, row in test.items():
            low, high = row["ci95_low"], row["ci95_high"]
            if low <= 0 <= high:
                lines.append(f"- The Test interaction interval for {metric} includes zero.")
            else:
                direction = "positive" if low > 0 else "negative"
                lines.append(f"- The Test interaction for {metric} is {direction} under the frozen "
                             "definition, conditional on the saved training runs.")
    lines += ["", "## H3 filtering and controls", "",
              "All values below come from Step 2. Differences are SwapFilter minus the comparison "
              "recipe. The full Text comparison changes training-set size and composition. The "
              "Random Control comparison holds size fixed. The original Stratified Control also "
              "matches strata defined by content-aligned Teacher confidence and response-length gap.",
              "", "| Split | Reference | Metric | Difference [95% CI] | Seed SD | s0 / s1 / s2 |",
              "| --- | --- | --- | ---: | ---: | --- |"]
    for row in h3:
        effects = " / ".join(fixed(row.get(f"difference_s{s}", "")) for s in stats.SEEDS)
        lines.append(f"| {row['split']} | {row['right']} | {row['metric']} | "
                     f"{with_ci(row, 'difference')} | {sd(row.get('difference_seed_sd', ''))} | "
                     f"{effects} |")
    for issue in dict.fromkeys(row["issue"] for row in h3 if row["issue"]):
        lines.append(f"- **Blocked H3 comparison.** {issue}")
    for control in H3_REFERENCES:
        rows = [row for row in h3 if row["split"] == "test" and row["right"] == control]
        if not all(row["status"] == "complete" for row in rows):
            continue
        values = {row["metric"]: row for row in rows}
        wins = {metric: sum(direction * float(values[metric][f"difference_s{s}"]) > 0
                            for s in stats.SEEDS)
                for metric, direction in (("abs_B_pos", -1), ("F_flip", -1), ("A", 1))}
        lines += ["", f"On Test versus {control}, SwapFilter has "
                  f"Δ|B_pos| {with_ci(values['abs_B_pos'], 'difference')}, "
                  f"ΔF_flip {with_ci(values['F_flip'], 'difference')}, and "
                  f"ΔA {with_ci(values['A'], 'difference')}. "
                  f"Absolute bias fell in {wins['abs_B_pos']}/3 seeds, flips fell in "
                  f"{wins['F_flip']}/3, and agreement rose in {wins['A']}/3."]
    lines += ["", "**Original control limitation.** Content-aligned confidence can fall when "
              "two individually confident orders favor different responses. Matching on this "
              "measure partly matches on order consistency itself. The original strata can "
              "therefore favor overlap with SwapFilter. The pinned E3 build plan reports "
              "Jaccard overlap of about 0.88 across the three constructed controls. The "
              "contrasts do not establish that swap consistency "
              "alone caused the differences.",
              "", "**Within-order control.** Averaging the two per-order maximum verdict "
              "probabilities would avoid directly penalizing disagreement between orders. "
              "The inspected local Git refs and shared GCS run/data listings contained no "
              "separate identified implementation, constructed table, or evaluated run for "
              "that proposal. Construction and training status remain unverified. The "
              "H3 table uses the original strat-swapsize runs.",
              "", "Intervals quantify prompt-sampling uncertainty conditional on the trained "
              "runs. Seed SDs describe the three observed seed differences. Step 3 does not "
              "apply a matched-agreement verdict or a multiplicity adjustment."]
    return "\n".join(lines) + "\n"


def write_table(path, rows, fields):
    step1.write_csv(path, [{key: row.get(key, "") for key in fields} for row in rows], fields)


def run(output, cache, threshold_path, n_boot, seed):
    seeds, seed_issue = read_independent(output / "seed_summary.csv",
                                         ("split", "condition", "metric"))
    paired, paired_issue = read_independent(output / "paired_comparisons.csv",
                                             ("split", "left", "right", "metric"))
    try:
        selected = select_temperature(seeds)
        selection_issue = ""
    except (ValueError, KeyError) as exc:
        selected, selection_issue = None, seed_issue or str(exc)
    selection = list(selection_rows(seeds, selected, selection_issue))
    temperatures = list(temperature_rows(seeds, paired, selected, seed_issue, paired_issue))
    h3 = list(h3_rows(paired, paired_issue))
    bins, interactions, provenance = confidence_analysis(
        output, cache, threshold_path, selected, selection_issue, n_boot, seed)
    provenance_fields = ["cut_low", "cut_high", "confidence_commit", "implementation_sha256",
                         "confidence_artifact", "metadata_sha256"]
    output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as directory:
        staging = Path(directory)
        write_table(staging / "h2_temperature_selection.csv", selection, list(selection[0]))
        write_table(staging / "h2_temperature_summary.csv", temperatures, [
            "split", "temperature", "condition", "selected", "metric", "status", "issue",
            *SEED_FIELDS, "vs_text_status", "vs_text_issue", *(f"vs_text_{k}" for k in PAIRED_FIELDS),
        ])
        write_table(staging / "h2_confidence_bins.csv", bins, [
            "split", "temperature", "bin", "condition", "metric", "n_pairs", "n_prompt_clusters",
            "s0", "s1", "s2", "mean", "sample_sd", "status", "issue", *provenance_fields,
        ])
        write_table(staging / "h2_interactions.csv", interactions, [
            "split", "temperature", "metric", "low_effect", "high_effect", "interaction",
            "interaction_s0", "interaction_s1", "interaction_s2", "interaction_seed_sd",
            "ci95_low", "ci95_high", "n_boot", "rng_seed", "empty_low_replicates",
            "empty_high_replicates", "valid_replicates", "undefined_replicates", "status", "issue",
            *provenance_fields,
        ])
        write_table(staging / "h3_comparisons.csv", h3,
                    ["split", "left", "right", "metric", *PAIRED_FIELDS, "status", "issue"])
        (staging / "step3_summary.md").write_text(
            summary(selection, temperatures, bins, interactions, h3, provenance, n_boot, seed),
            encoding="utf-8")
        for path in staging.iterdir():
            path.replace(output / path.name)
    return selected, bins, interactions, h3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--confidence-metadata", type=Path, default=CONF_CACHE)
    args = parser.parse_args()
    if args.n_boot < 1 or args.seed < 0:
        parser.error("--n-boot must be positive and --seed must be nonnegative")
    selected, bins, interactions, h3 = run(OUTPUT, stats.CACHE, args.confidence_metadata,
                                         args.n_boot, args.seed)
    print(f"T*={selected if selected else 'blocked'}. "
          f"Confidence bin rows: {len(bins)}. "
          f"Defined interactions: {sum(r['status'] == 'ok' for r in interactions)}/{len(interactions)}. "
          f"H3 contrast rows: {sum(r['status'] == 'complete' for r in h3)}/{len(h3)}.")


if __name__ == "__main__":
    main()
