"""Seed summaries and paired prompt-cluster bootstrap for saved E3 verdicts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
import pyarrow.parquet as pq

import collect_results as step1
from posbias import core, metrics

OUTPUT = step1.HERE / "outputs"
CACHE = step1.HERE / "cache"
SEEDS = (0, 1, 2)
CONDITIONS = (*step1.CONDITIONS, "text", "teacher")
CONTRASTS = (*((condition, "text") for condition in step1.CONDITIONS),
             ("swapfilter", "rand-swapsize"), ("swapfilter", "strat-swapsize"))
PRIMITIVES = ("B_pos", "F_flip", "A", "decisive_pair_coverage", "A_half")
COMPARISON_METRICS = ("B_pos", "abs_B_pos", *PRIMITIVES[1:])
SEED_METRICS = (*COMPARISON_METRICS, "tie_rate", "invalid_rate")
STATE_COLUMNS = ["h", "v_xy", "v_yx", "c_xy", "c_yx"]


def read_expected(path, expected):
    rows = {}
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            unit = step1.Unit(row["experiment"], row["condition"], int(row["seed"]), row["split"])
            if unit in rows:
                raise ValueError(f"{path.name}: duplicate {unit.prefix}")
            rows[unit] = row
    missing, extra = expected - rows.keys(), rows.keys() - expected
    if missing or extra:
        raise ValueError(f"{path.name}: missing={sorted(u.prefix for u in missing)}, "
                         f"extra={sorted(u.prefix for u in extra)}")
    return rows


def step1_inputs(output):
    e3, e1 = set(step1.E3), set(step1.E1)
    inventory = read_expected(output / "completeness.csv", e3)
    inventory.update(read_expected(output / "baseline_inventory.csv", e1))
    alignment = read_expected(output / "alignment_summary.csv", e3 | e1)
    saved = read_expected(output / "metrics_long.csv", e3 | e1)
    for unit, row in inventory.items():
        if row["status"] != "complete" or saved[unit]["unit_status"] != "complete":
            raise ValueError(f"{unit.prefix}: Step 1 status is not complete: {row['issues']}")
        aligned = alignment[unit]
        if aligned["prediction_status"] != "valid" or aligned["pair_alignment"] != "aligned":
            raise ValueError(f"{unit.prefix}: Step 1 reports invalid or misaligned predictions")
        if aligned["settings_status"] != "same" and not (
            unit.experiment == "e1" and aligned["settings_status"] == "partial"
        ):
            raise ValueError(f"{unit.prefix}: Step 1 found incompatible or unchecked settings")
    if len({inventory[u]["pairs_sha256"] for u in e3}) != 1:
        raise ValueError("Step 1 records different E3 frozen-input hashes")
    return inventory, alignment, saved


def cache_path(unit, row, name, cache, allow_download):
    generation = json.loads(row["object_generations"]).get(name, "")
    if isinstance(generation, str) and generation.startswith("file:"):
        path = Path(generation.removeprefix("file:"))
        if not path.is_file():
            raise ValueError(f"{path}: file recorded by Step 1 (--local-root) is missing")
        return path
    if not isinstance(generation, str) or not generation.isdecimal():
        raise ValueError(f"{unit.prefix}/{name}: Step 1 did not record a GCS generation")
    uri = f"{step1.BUCKET}/{unit.prefix}/{name}#{generation}"
    path = cache / hashlib.sha256(uri.encode()).hexdigest()
    if path.is_file():
        return path
    if not allow_download:
        raise ValueError(f"cache missing {uri}. Use --download-missing to read that generation.")
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        download = Path(tmp) / name
        result = step1.gcloud("cp", uri, str(download))
        if result.returncode or not download.is_file():
            raise ValueError(f"cannot read {uri}: {step1.cloud_error(result.stderr)}")
        download.replace(path)
    return path


def load_pairs(unit, row, cache, allow_download):
    prediction = cache_path(unit, row, "presentations.parquet", cache, allow_download)
    if unit.experiment == "e3":
        marker = cache_path(unit, row, "complete.json", cache, allow_download)
        if step1.sha256(prediction) != step1.read_json(marker)["outputs"]["presentations.parquet"]:
            raise ValueError(f"{unit.prefix}: prediction SHA-256 differs from Step 1 marker")
    frame = pq.read_table(prediction, columns=step1.KEYS).to_pandas()
    if frame.isna().any().any() or (
        frame.groupby("pair_id")[["prompt_id", "human_label"]].nunique() != 1
    ).any().any():
        raise ValueError(f"{unit.prefix}: null or conflicting pair metadata")
    # Shared conversion also rejects duplicate keys and incomplete XY/YX presentations.
    if not frame["order"].isin(core.ORDERS).all():
        raise ValueError(f"{unit.prefix}: unexpected presentation order")
    if not frame["human_label"].isin((core.Content.X, core.Content.Y, core.Content.TIE)).all():
        raise ValueError(f"{unit.prefix}: unexpected human label")
    return metrics.pair_table(frame).sort_values("pair_id", ignore_index=True)


def align_pairs(unit, pairs, reference, saved_alignment):
    mapped = dict(zip(pairs["pair_id"], zip(pairs["prompt_id"], pairs["h"])))
    if len(mapped) != len(pairs) or len(mapped) != int(saved_alignment["observed_pairs"]):
        raise ValueError(f"{unit.prefix}: pair count differs from Step 1")
    if pairs["prompt_id"].nunique() != int(saved_alignment["observed_prompt_clusters"]):
        raise ValueError(f"{unit.prefix}: prompt count differs from Step 1")
    if reference is not None:
        detail = {}
        if step1.compare(mapped, reference, detail) != "aligned":
            raise ValueError(f"{unit.prefix}: misaligned pair or prompt identities: {detail}")
    return mapped


def verify_saved(unit, pairs, saved):
    point = metrics.metrics_from_pairs(pairs)
    for key in step1.METRICS:
        value, raw = point[key], saved.get(f"greedy_{key}", "")
        if not raw or not np.isclose(value, float(raw), atol=1e-12, rtol=1e-12, equal_nan=True):
            raise ValueError(f"{unit.prefix}: greedy {key} disagrees with Step 1 ({value} vs {raw})")
    return point


def cluster_totals(pairs, cluster_ids, cluster_count, state_cache):
    """Encode metric numerators and eligible-pair counts with the shared scorer.

    These four metrics have a constant denominator contribution per eligible pair.
    The shared scorer determines each pair-state's value and whether it is defined.
    """
    states = pairs[STATE_COLUMNS]
    for index in states.drop_duplicates().index:
        row = states.loc[[index]]
        state = tuple(row.iloc[0])
        if state not in state_cache:
            scored = metrics.metrics_from_pairs(row)
            state_cache[state] = np.array([scored[name] for name in PRIMITIVES])
    values = np.array([state_cache[state] for state in states.itertuples(index=False, name=None)])
    eligible = np.isfinite(values)
    counts = np.concatenate([np.where(eligible, values, 0.0), eligible], axis=1)
    result = np.zeros((cluster_count, counts.shape[1]))
    np.add.at(result, cluster_ids, counts)
    return result


def evaluate_totals(totals):
    numerator, denominator = np.split(totals, 2, axis=-1)
    scores = np.full(numerator.shape, np.nan)
    np.divide(numerator, denominator, out=scores, where=denominator != 0)
    return np.concatenate([scores[..., :1], np.abs(scores[..., :1]), scores[..., 1:]], axis=-1)


def cluster_weights(rng, n_clusters, n_boot, batch_size=128):
    """Yield multiplicities, preserving every repeated prompt and all its pairs."""
    for offset in range(0, n_boot, batch_size):
        draws = rng.integers(n_clusters, size=(min(batch_size, n_boot - offset), n_clusters))
        yield np.array([np.bincount(draw, minlength=n_clusters) for draw in draws], dtype=float)


def bootstrap(totals, rng, n_boot):
    blocks = np.concatenate(totals, axis=1)
    result = []
    for weights in cluster_weights(rng, len(blocks), n_boot):
        weighted = (weights @ blocks).reshape(len(weights), len(totals), -1)
        result.append(evaluate_totals(weighted))
    return np.concatenate(result, axis=0)


def summarize_seeds(values):
    values = np.asarray(values, dtype=float)
    finite = bool(np.isfinite(values).all())
    return dict(mean=float(values.mean()) if finite else "",
                sample_sd=float(values.std(ddof=1)) if finite and len(values) > 1 else "",
                status="ok" if finite else "undefined_seed_metric")


def summarize_bootstrap(samples, point):
    valid = int(np.isfinite(samples).sum())
    undefined = len(samples) - valid
    status = "undefined_point" if not np.isfinite(point) else (
        "undefined_replicates" if undefined else "ok"
    )
    result = dict(status=status, valid_replicates=valid, undefined_replicates=undefined,
                  ci95_low="", ci95_high="", ci90_two_sided_low="", ci90_two_sided_high="")
    if status == "ok":
        lo, hi, lo90, hi90 = np.quantile(samples, [0.025, 0.975, 0.05, 0.95])
        result.update(ci95_low=float(lo), ci95_high=float(hi),
                      ci90_two_sided_low=float(lo90), ci90_two_sided_high=float(hi90))
    return result


def scalar(value):
    return float(value) if np.isfinite(value) else ""


def seed_rows(split, points):
    for condition in CONDITIONS:
        seeds = (0,) if condition == "teacher" else SEEDS
        for metric in SEED_METRICS:
            values = [points[condition, seed][metric] for seed in seeds]
            yield dict(split=split, condition=condition, metric=metric, n_seeds=len(seeds),
                       **{f"s{seed}": scalar(value) for seed, value in zip(seeds, values)},
                       **summarize_seeds(values))


def comparison_rows(split, points, draws, run_indices, n_pairs, n_clusters, n_boot, seed):
    for left, right in CONTRASTS:
        lhs = np.array([run_indices[left, s] for s in SEEDS])
        rhs = np.array([run_indices[right, s] for s in SEEDS])
        # Seed IDs give the descriptive pairing. Evaluation draws are shared across every run.
        deltas = draws[:, lhs, :] - draws[:, rhs, :]
        for j, metric in enumerate(COMPARISON_METRICS):
            a = np.array([points[left, s][metric] for s in SEEDS])
            b = np.array([points[right, s][metric] for s in SEEDS])
            by_seed = a - b
            delta = by_seed.mean()
            base = dict(split=split, left=left, right=right, metric=metric)
            sampled = deltas[:, :, j]
            aggregate = sampled.mean(axis=1)
            ci = summarize_bootstrap(aggregate, delta)
            main = dict(**base, n_matched_seeds=len(SEEDS), left_mean=scalar(a.mean()),
                        right_mean=scalar(b.mean()), difference=scalar(delta),
                        **{f"difference_s{s}": scalar(by_seed[s]) for s in SEEDS},
                        difference_seed_sd=summarize_seeds(by_seed)["sample_sd"], **ci)
            def record(level, value, interval):
                return dict(**base, aggregation=level, difference=scalar(value),
                            n_pairs=n_pairs, n_prompt_clusters=n_clusters,
                            n_boot=n_boot, rng_seed=seed, **interval)
            detail = [record("seed_mean", delta, ci)]
            detail.extend(record(f"s{s}", by_seed[s], summarize_bootstrap(sampled[:, s], by_seed[s]))
                          for s in SEEDS)
            yield main, detail


def analyze(output, cache, n_boot, seed, allow_download=False):
    inventory, alignment, saved = step1_inputs(output)
    summaries, comparisons, details, split_counts = [], [], [], {}
    streams = np.random.SeedSequence(seed).spawn(len(step1.SPLITS))
    bootstrap_seconds = 0.0
    for split, stream in zip(step1.SPLITS, streams):
        points, run_indices, totals, state_cache = {}, {}, [], {}
        reference = None
        for unit in (*step1.E3, *step1.E1):
            if unit.split != split:
                continue
            pairs = load_pairs(unit, inventory[unit], cache, allow_download)
            mapped = align_pairs(unit, pairs, reference, alignment[unit])
            if reference is None:
                reference = mapped
                reference_ids = pairs["pair_id"].to_numpy()
                prompts, cluster_ids = np.unique(pairs["prompt_id"].to_numpy(), return_inverse=True)
                split_counts[split] = (len(pairs), len(prompts))
            if not np.array_equal(pairs["pair_id"].to_numpy(), reference_ids):
                raise ValueError(f"{unit.prefix}: sorted pair order differs from split reference")
            run = unit.condition, unit.seed
            points[run] = verify_saved(unit, pairs, saved[unit])
            if unit.condition == "teacher":
                continue
            run_totals = cluster_totals(pairs, cluster_ids, len(prompts), state_cache)
            expected = [points[run][key] for key in COMPARISON_METRICS]
            if not np.allclose(evaluate_totals(run_totals.sum(axis=0)), expected,
                               rtol=1e-12, atol=1e-12, equal_nan=True):
                raise ValueError(f"{unit.prefix}: cluster totals disagree with the shared scorer")
            run_indices[run] = len(totals)
            totals.append(run_totals)
        start = time.perf_counter()
        draws = bootstrap(totals, np.random.default_rng(stream), n_boot)
        bootstrap_seconds += time.perf_counter() - start
        summaries.extend(seed_rows(split, points))
        for row, detail in comparison_rows(split, points, draws, run_indices,
                                           *split_counts[split], n_boot, seed):
            comparisons.append(row)
            details.extend(detail)
    return summaries, comparisons, details, split_counts, bootstrap_seconds


def markdown(summaries, comparisons, details, split_counts, n_boot, seed):
    def estimate(row):
        if row["status"] != "ok":
            return row["status"]
        point = f"{row['mean']:+.4f}"
        return point if row["sample_sd"] == "" else f"{point} ± {row['sample_sd']:.4f}"

    def effect(row):
        if row["status"] != "ok":
            return row["status"]
        return f"{row['difference']:+.4f} [{row['ci95_low']:+.4f}, {row['ci95_high']:+.4f}]"

    lines = ["# E3 Step 2 statistical evaluation", "",
             f"Greedy verdicts from 54 E3 units and 12 E1 baseline units. All saved greedy point "
             f"metrics matched the shared scorer. Bootstrap replicates per split: {n_boot:,}. "
             f"RNG seed: {seed}.", "",
             "Bootstrap intervals quantify prompt-sampling uncertainty, conditional on the saved "
             "training runs. Seed SDs are descriptive sample SDs. Teacher is one run.", ""]
    for split, (n_pairs, n_prompts) in split_counts.items():
        lines += [f"## {split.title()}", "",
                  f"{n_pairs:,} frozen pairs from {n_prompts:,} prompt clusters.", "",
                  "### Seed means and sample SDs", "",
                  "| Condition | " + " | ".join(SEED_METRICS) + " |",
                  "| --- |" + " ---: |" * len(SEED_METRICS)]
        for condition in CONDITIONS:
            values = [estimate(r) for r in summaries if r["split"] == split
                      and r["condition"] == condition]
            lines.append(f"| {condition} | " + " | ".join(values) + " |")
        lines += ["", "### Paired seed-mean differences and two-sided 95% CIs", "",
                  "| Contrast | " + " | ".join(COMPARISON_METRICS) + " |",
                  "| --- |" + " ---: |" * len(COMPARISON_METRICS)]
        for left, right in CONTRASTS:
            values = [effect(r) for r in comparisons if r["split"] == split
                      and (r["left"], r["right"]) == (left, right)]
            lines.append(f"| {left} − {right} | " + " | ".join(values) + " |")
        lines.append("")
    undefined = [row for row in details if row["status"] != "ok"]
    undefined_seeds = [row for row in summaries if row["status"] != "ok"]
    lines += ["## Validation and limits", "",
              f"- {len(summaries)} seed-summary rows, {len(comparisons)} seed-mean contrast rows, "
              f"and {len(details)} bootstrap-summary rows.",
              f"- {len(undefined_seeds)} undefined seed-summary rows and {len(undefined)} "
              "bootstrap rows with undefined points or replicates. Affected intervals are blank.",
              "- A_half scores a TIE verdict 1/2 and is the agreement score of the matched-agreement "
              "rule. Its inputs are the two-sided 90% CI endpoints (5th and 95th percentiles), stored "
              "for every contrast. Step 2 applies no verdict; Step 4 does.",
              "- Numeric seed IDs match the frozen training protocol and both runners use the seed "
              "argument. E1 Text uses the original trainer and E3 uses the shared trainer. Filtering "
              "can alter examples or schedules, so seed IDs alone do not establish independence "
              "or identical training draws.",
              "- The legacy E1 configs leave backend, limit_pairs, max_model_len, n_boot and "
              "pairs_sha256 unrecorded. Step 1 verified exact prediction alignment for each split.",
              "- Intervals are per contrast and metric, without a multiplicity adjustment. "
              "No recipe or temperature is selected here."]
    if undefined or undefined_seeds:
        lines.append("- Resolve undefined statistics listed in the CSVs before using them in Step 3.")
    else:
        lines.append("- No missing predictions, alignment failures or undefined statistics blocked Step 2.")
    return "\n".join(lines) + "\n"


def write_outputs(output, summaries, comparisons, details, split_counts, n_boot, seed):
    # Stage only the four Step 2 files. Step 1 remains read-only.
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        staging = Path(tmp)
        step1.write_csv(staging / "seed_summary.csv", summaries,
                        ["split", "condition", "metric", "n_seeds", "s0", "s1", "s2",
                         "mean", "sample_sd", "status"])
        step1.write_csv(staging / "paired_comparisons.csv", comparisons, list(comparisons[0]))
        step1.write_csv(staging / "bootstrap_summary.csv", details, list(details[0]))
        (staging / "step2_summary.md").write_text(
            markdown(summaries, comparisons, details, split_counts, n_boot, seed), encoding="utf-8")
        for path in staging.iterdir():
            path.replace(output / path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--download-missing", action="store_true",
                        help="fetch absent predictions/markers at their Step 1 generations")
    args = parser.parse_args()
    if args.n_boot < 1 or args.seed < 0:
        parser.error("--n-boot must be positive and --seed must be nonnegative")
    start = time.perf_counter()
    try:
        summaries, comparisons, details, sizes, elapsed = analyze(
            OUTPUT, CACHE, args.n_boot, args.seed, args.download_missing)
        write_outputs(OUTPUT, summaries, comparisons, details, sizes, args.n_boot, args.seed)
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"Step 2 stopped: {exc}\n")
    print(f"Validated {len(step1.E3)} E3 and {len(step1.E1)} baseline units against Step 1.")
    print(f"Wrote {len(summaries)} seed rows, {len(comparisons)} comparisons, "
          f"and {len(details)} bootstrap rows.")
    undefined = sum(row["status"] != "ok" for row in details)
    print(f"Undefined bootstrap rows: {undefined}. Bootstrap: {elapsed:.2f}s. "
          f"End to end: {time.perf_counter() - start:.2f}s.")


if __name__ == "__main__":
    main()
