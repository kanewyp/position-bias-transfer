"""Read-only Step 1 inventory and validation of saved E3 and E1 evaluations."""

from __future__ import annotations

import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

import pandas as pd
import pyarrow.parquet as pq

from posbias import core, metrics

HERE = Path(__file__).resolve().parent
BUCKET = "gs://fme-team-bucket"
SPLITS = ("val", "test", "ood")
CONDITIONS = ("soft-t1", "soft-t2", "soft-t4", "swapfilter", "rand-swapsize", "strat-swapsize")
PAYLOAD = ("config.json", "metrics.json", "presentations.parquet")
FILES = ("complete.json", *PAYLOAD)
# Metrics the evaluator saves in metrics.json. A_half is derived from the same saved verdicts
# during analysis (Step 2) and is checked there against posbias.metrics.
METRICS = tuple(key for key in metrics.metrics_from_pairs(pd.DataFrame(
    columns=["h", "v_xy", "v_yx", "c_xy", "c_yx"]
)) if key != "A_half")
KEYS = ["pair_id", "order", "prompt_id", "human_label", "greedy_slot"]
IDENTITY = ("condition", "seed", "model", "split", "backend", "limit_pairs",
            "pairs_sha256", "adapter_sha256", "prompt_version", "n_boot", "max_model_len")
SETTINGS = ("model", "backend", "limit_pairs", "pairs_sha256", "prompt_version", "n_boot",
            "max_model_len", "versions", "provenance")
STUDENT = "Qwen/Qwen2.5-1.5B-Instruct"
TEACHER = "Qwen/Qwen2.5-7B-Instruct"
SHA = re.compile(r"[a-f0-9]{64}")


@dataclass(frozen=True)
class Unit:
    experiment: str
    condition: str
    seed: int
    split: str

    @property
    def run(self):
        return f"{self.condition}__s{self.seed}"

    @property
    def prefix(self):
        return f"runs/{self.experiment}/{self.run}/eval/{self.split}"

    def fields(self):
        return dict(experiment=self.experiment, condition=self.condition, seed=self.seed,
                    split=self.split, artifact_prefix=f"{BUCKET}/{self.prefix}")


E3 = [Unit("e3", c, s, split) for c in CONDITIONS for s in range(3) for split in SPLITS]
E1 = [Unit("e1", c, s, split) for c, seeds in (("teacher", (0,)), ("text", range(3)))
      for s in seeds for split in SPLITS]


def json_cell(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def gcloud(*args):
    env = {**os.environ, "CLOUDSDK_CORE_DISABLE_PROMPTS": "1",
           "CLOUDSDK_STORAGE_PROCESS_COUNT": "1", "CLOUDSDK_STORAGE_THREAD_COUNT": "1",
           "CLOUDSDK_STORAGE_SLICED_OBJECT_DOWNLOAD_MAX_COMPONENTS": "1"}
    return subprocess.run(["gcloud", "storage", *args], env=env, text=True,
                          capture_output=True, timeout=300)


def cloud_error(exc):
    return " ".join(str(exc).split())[-1200:]


def matches_object(path, size, md5):
    if not path.is_file() or path.stat().st_size != size:
        return False
    if md5 is None:
        return True  # gcloud validates transfer checksums, including for composite objects.
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, lambda: hashlib.md5(usedforsecurity=False))
    return base64.b64encode(checksum.digest()).decode("ascii") == md5


class Cloud:
    def __init__(self, cache):
        self.cache = cache
        self.objects = {}
        self.errors = {}
        for experiment in ("e3", "e1"):
            pattern = f"{BUCKET}/runs/{experiment}/*/eval/*/*"
            try:
                result = gcloud("ls", "--json", pattern)
                if result.returncode:
                    # The CLI's no-match diagnostic is different from an auth/HTTP failure.
                    if result.stderr.strip() == "ERROR: (gcloud.storage.ls) One or more URLs matched no objects.":
                        continue
                    raise ValueError(result.stderr)
                entries = json.loads(result.stdout)
                if not isinstance(entries, list):
                    raise ValueError("unexpected gcloud inventory response")
                for item in entries:
                    if item.get("type") == "cloud_object":
                        obj = item["metadata"]
                        uri = f"{BUCKET}/{obj['name']}#{obj['generation']}"
                        if obj["bucket"] != BUCKET.removeprefix("gs://") or item["url"] != uri:
                            raise ValueError("unexpected bucket or generation in listing")
                        self.objects[obj["name"]] = (uri, int(obj["size"]), obj.get("md5Hash"))
            except (ValueError, TypeError, KeyError, OSError, subprocess.SubprocessError) as exc:
                self.errors[experiment] = cloud_error(exc)

    def get(self, unit):
        states, paths, issues, pending = {}, {}, [], {}
        error = self.errors.get(unit.experiment)
        if error is not None:
            return dict.fromkeys(FILES, "inaccessible"), {}, [f"inventory: {error}"], {}
        generations = {}
        for name in FILES:
            record = self.objects.get(f"{unit.prefix}/{name}")
            if record is None:
                states[name] = "missing"
                continue
            uri, size, md5 = record
            generations[name] = uri.rsplit("#", 1)[1]
            cached = self.cache / hashlib.sha256(uri.encode()).hexdigest()
            if matches_object(cached, size, md5):
                states[name], paths[name] = "present", cached
            else:
                pending[name] = uri, size, md5, cached
        if pending:
            self.cache.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=self.cache) as directory:
                try:
                    result = gcloud("cp", *(info[0] for info in pending.values()), directory)
                    if result.returncode:
                        issues.append(f"download: {cloud_error(result.stderr)}")
                except (OSError, subprocess.SubprocessError) as exc:
                    issues.append(f"download: {cloud_error(exc)}")
                for name, (_, size, md5, cached) in pending.items():
                    downloaded = Path(directory) / name
                    if matches_object(downloaded, size, md5):
                        downloaded.replace(cached)
                        states[name], paths[name] = "present", cached
                    else:
                        states[name] = "inaccessible"
                        issues.append(f"{name}: listed generation could not be read or verified")
        return states, paths, issues, generations


class Local:
    def __init__(self, root):
        self.root = root

    def get(self, unit):
        paths = {name: self.root / unit.prefix / name for name in FILES}
        paths = {name: path for name, path in paths.items() if path.is_file()}
        # A local mirror has no GCS generations; record the file itself so Step 2 reads it directly.
        generations = {name: f"file:{path}" for name, path in paths.items()}
        return {name: "present" if name in paths else "missing" for name in FILES}, paths, [], generations


def read_json(path):
    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    value = json.loads(path.read_text(), object_pairs_hook=unique)
    if not isinstance(value, dict):
        raise ValueError("expected JSON object")
    return value


def number(value):
    return type(value) in (int, float) and not math.isinf(value)


def metric_groups(saved, formal, issues):
    row = {}
    for mode in ("greedy", "constrained"):
        group = saved.get(mode)
        if not isinstance(group, dict):
            if mode == "greedy" or formal or mode in saved:
                issues.append(f"metrics.json: missing or invalid {mode} object")
            continue
        for key in METRICS:
            value = group.get(key)
            if not number(value):
                issues.append(f"metrics.json: missing or invalid {mode}.{key}")
            else:
                row[f"{mode}_{key}"] = value
    if "greedy_ci95" in saved:
        ci = saved["greedy_ci95"]
        if not isinstance(ci, dict):
            issues.append("metrics.json: invalid greedy_ci95 object")
        else:
            for key, bounds in ci.items():
                if (not isinstance(bounds, list) or len(bounds) != 2
                        or not all(number(x) for x in bounds)
                        or (math.isnan(bounds[0]) != math.isnan(bounds[1]))
                        or bounds[0] > bounds[1]):
                    issues.append(f"metrics.json: invalid greedy_ci95.{key}")
            row["saved_single_run_greedy_ci95"] = json_cell(ci)
    return row


def validate_config(cfg, unit, issues):
    formal = unit.experiment == "e3"
    expected = {"condition": unit.condition, "seed": unit.seed, "split": unit.split,
                "prompt_version": core.PROMPT_VERSION,
                "model": TEACHER if unit.condition == "teacher" else STUDENT}
    if formal:
        expected.update(backend="vllm", limit_pairs=None, max_model_len=2064,
                        development_only=False)
    for key, want in expected.items():
        required = formal or key != "seed" or unit.condition != "teacher"
        if (required or key in cfg) and (
            key not in cfg or type(cfg[key]) is not type(want) or cfg[key] != want
        ):
            issues.append(f"config.json: {key}={cfg.get(key)!r}, expected {want!r}")
    for key in ("n_pairs", "n_prompt_clusters", "n_decisive_human_pairs", "n_boot"):
        if formal or key in cfg or key == "n_pairs":
            value = cfg.get(key)
            minimum = 0 if key == "n_decisive_human_pairs" else 1
            if type(value) is not int or value < minimum:
                issues.append(f"config.json: missing or invalid {key}")
    for key in ("pairs_sha256", "adapter_sha256"):
        if formal or key in cfg:
            if not isinstance(cfg.get(key), str) or not SHA.fullmatch(cfg[key]):
                issues.append(f"config.json: missing or invalid {key}")
    for key in ("versions", "provenance"):
        if key in cfg and not isinstance(cfg[key], dict):
            issues.append(f"config.json: invalid {key}")


def validate_marker(marker, cfg, paths, issues):
    identity = marker.get("identity")
    if not isinstance(identity, dict) or set(identity) != set(IDENTITY):
        issues.append("complete.json: missing or unexpected identity fields")
    elif cfg is not None:
        for key in IDENTITY:
            if key not in cfg or type(identity[key]) is not type(cfg[key]) or identity[key] != cfg[key]:
                issues.append(f"complete.json: identity differs from config for {key}")
    hashes = marker.get("outputs")
    if not isinstance(hashes, dict) or set(hashes) != set(PAYLOAD):
        issues.append("complete.json: expected hashes for config, metrics and predictions")
        return
    for name in PAYLOAD:
        expected = hashes[name]
        if not isinstance(expected, str) or not SHA.fullmatch(expected):
            issues.append(f"complete.json: invalid SHA-256 for {name}")
        elif name in paths and sha256(paths[name]) != expected:
            issues.append(f"complete.json: SHA-256 mismatch for {name}")


def examples(ids):
    return sorted(map(str, ids))[:5]


def predictions(path, unit, cfg, saved, issues, alignment):
    from numpy import isfinite

    parquet = pq.ParquetFile(path)
    names = set(parquet.schema_arrow.names)
    required = set(KEYS)
    if unit.experiment == "e3":
        required.update(("split", "constrained_slot", "lp_a", "lp_b", "lp_c", "scoring_method"))
    missing = required - names
    if missing:
        issues.append(f"predictions: missing columns {sorted(missing)}")
        return None
    cols = required | (names & {"split", "constrained_slot"})
    frame = parquet.read(columns=sorted(cols)).to_pandas()
    problems = []
    if frame.empty:
        problems.append("empty predictions")
    for col in cols:
        if frame[col].isna().any():
            problems.append(f"null {col}")
    for col in ("pair_id", "prompt_id"):
        if not frame[col].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            problems.append(f"{col} must contain nonempty string identifiers")
    for col, allowed in (
        ("order", list(core.ORDERS)),
        ("human_label", [core.Content.X, core.Content.Y, core.Content.TIE]),
        ("greedy_slot", list(core.Slot)),
        ("constrained_slot", list(core.Slot)),
        ("split", [unit.split]),
    ):
        if col in frame and not frame[col].isin(allowed).all():
            problems.append(f"unexpected {col} values")
    if unit.experiment == "e3":
        if not frame["scoring_method"].isin(("topk", "exact")).all():
            problems.append("unexpected scoring_method values")
        try:
            if not isfinite(frame[["lp_a", "lp_b", "lp_c"]].to_numpy()).all():
                problems.append("non-finite verdict scores")
        except TypeError:
            problems.append("non-numeric verdict scores")
    by_pair = frame.groupby("pair_id", sort=False, dropna=False)
    duplicate = frame.duplicated(["pair_id", "order"], keep=False)
    bad_orders = (by_pair.size() != 2) | (by_pair["order"].nunique() != 2)
    bad_orders |= ~frame["order"].isin(core.ORDERS).groupby(
        frame["pair_id"], sort=False, dropna=False
    ).all()
    bad_metadata = (by_pair[["prompt_id", "human_label"]].nunique(dropna=False) != 1).any(axis=1)
    for label, affected in (
        ("duplicate pair/order", frame.loc[duplicate, "pair_id"].unique()),
        ("pairs without exactly one XY and YX", bad_orders[bad_orders].index),
        ("pairs with conflicting prompt_id/human_label", bad_metadata[bad_metadata].index),
    ):
        if len(affected):
            problems.append(f"{label}: {len(affected)} pairs, examples {examples(affected)}")
    pairs = frame.drop_duplicates("pair_id")
    alignment.update(n_presentations=len(frame), observed_pairs=len(pairs),
                     observed_prompt_clusters=pairs["prompt_id"].nunique(),
                     duplicate_key_rows=int(duplicate.sum()), bad_order_pairs=int(bad_orders.sum()),
                     inconsistent_metadata_pairs=int(bad_metadata.sum()))
    if problems:
        issues.extend(f"predictions: {p}" for p in sorted(problems))
        return None

    counts = {"n_pairs": len(pairs), "n_prompt_clusters": pairs["prompt_id"].nunique(),
              "n_decisive_human_pairs": int((pairs["human_label"] != core.Content.TIE).sum())}
    if cfg:
        for key, got in counts.items():
            if key in cfg and cfg[key] != got:
                issues.append(f"config.json: {key}={cfg[key]!r}, predictions contain {got}")
    for mode in ("greedy", "constrained"):
        column = f"{mode}_slot"
        if column not in frame:
            if f"{mode}_n_pairs" in saved:
                issues.append(f"saved {mode} metrics lack corresponding predictions")
            continue
        if f"{mode}_n_pairs" not in saved:
            continue
        for key, actual in metrics.compute_metrics(frame, column).items():
            name = f"{mode}_{key}"
            if name in saved:
                point = saved[name]
                if not ((math.isnan(point) and math.isnan(actual))
                        or math.isclose(point, actual, abs_tol=1e-10, rel_tol=1e-10)):
                    issues.append(f"metrics.json: {mode}.{key} disagrees with predictions")
    return dict(zip(pairs["pair_id"], zip(pairs["prompt_id"], pairs["human_label"])))


def inspect(unit, fetched):
    states, paths, access_issues, generations = fetched
    formal = unit.experiment == "e3"
    needed = FILES if formal else PAYLOAD
    issues = []
    parsed = {}
    row = {**unit.fields(), "object_generations": json_cell(generations)}
    row.update({name.replace(".", "_"): states[name] for name in FILES})
    alignment = unit.fields()
    pair_map = None
    for name in ("config.json", "metrics.json", "complete.json"):
        if name in paths:
            try:
                parsed[name] = read_json(paths[name])
            except (ValueError, OSError) as exc:
                issues.append(f"{name}: {exc}")
    cfg = parsed.get("config.json")
    if cfg is not None:
        validate_config(cfg, unit, issues)
    for key in (*SETTINGS, "n_pairs", "n_prompt_clusters", "n_decisive_human_pairs"):
        if cfg is not None and key in cfg:
            row[key] = json_cell(cfg[key]) if isinstance(cfg[key], (dict, list)) else cfg[key]
    if "complete.json" in parsed:
        validate_marker(parsed["complete.json"], cfg, paths, issues)
    points = (metric_groups(parsed["metrics.json"], formal, issues)
              if "metrics.json" in parsed else {})
    if "presentations.parquet" in paths:
        try:
            pair_map = predictions(paths["presentations.parquet"], unit, cfg, points, issues, alignment)
        except (ValueError, TypeError, OSError, OverflowError) as exc:
            issues.append(f"predictions: {exc}")
    missing = [name for name in needed if states[name] == "missing"]
    if any(states[name] == "inaccessible" for name in needed):
        status = "inaccessible"
    elif issues:
        status = "invalid"
    elif not missing:
        status = "complete"
    elif all(states[name] == "missing" for name in needed):
        status = "missing"
    elif formal and states["complete.json"] == "missing":
        status = "incomplete"
    else:
        status = "missing_files"
    row.update(status=status, missing_files=json_cell(missing),
               issues=json_cell([*access_issues, *issues]))
    alignment["prediction_status"] = (
        "valid" if pair_map is not None else
        "invalid" if "presentations.parquet" in paths else states["presentations.parquet"]
    )
    point_row = None
    if "metrics.json" in paths:
        point_row = {**unit.fields(), "unit_status": status, **points}
    return row, alignment, point_row, pair_map, cfg or {}


def compare(pairs, reference, row):
    missing = reference.keys() - pairs.keys()
    extra = pairs.keys() - reference.keys()
    changed = [key for key in reference.keys() & pairs.keys() if pairs[key] != reference[key]]
    row.update(missing_pairs=len(missing), extra_pairs=len(extra), metadata_mismatches=len(changed),
               missing_examples=json_cell(examples(missing)), extra_examples=json_cell(examples(extra)),
               metadata_examples=json_cell(examples(changed)))
    return "mismatch" if missing or extra or changed else "aligned"


def annotate(unit, aligned, pairs, cfg, references):
    aligned.update(pair_alignment="unchecked", settings_status="unchecked")
    if unit.split not in references:
        return
    ref_run, ref_pairs, ref_cfg = references[unit.split]
    aligned["reference_run"] = ref_run
    if pairs is not None:
        aligned["pair_alignment"] = compare(pairs, ref_pairs, aligned)
    if not cfg:
        return
    keys = SETTINGS if unit.experiment == "e3" else (
        "backend", "limit_pairs", "pairs_sha256", "prompt_version", "max_model_len", "n_boot",
    )
    differences = {key: {"reference": ref_cfg[key], "observed": cfg[key]}
                   for key in keys if key in cfg and key in ref_cfg and cfg[key] != ref_cfg[key]}
    unrecorded = [key for key in keys if key not in cfg or key not in ref_cfg]
    aligned["settings_status"] = "different" if differences else "partial" if unrecorded else "same"
    aligned["settings_differences"] = json_cell({"different": differences, "unrecorded": unrecorded})


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


UNIT_FIELDS = list(E3[0].fields())
INVENTORY_FIELDS = [*UNIT_FIELDS, "status", *(name.replace(".", "_") for name in FILES),
                    "object_generations", "missing_files", "issues", *SETTINGS, "n_pairs",
                    "n_prompt_clusters", "n_decisive_human_pairs"]
ALIGNMENT_FIELDS = [*UNIT_FIELDS, "prediction_status", "n_presentations", "observed_pairs",
                    "observed_prompt_clusters", "duplicate_key_rows", "bad_order_pairs",
                    "inconsistent_metadata_pairs", "reference_run", "pair_alignment", "missing_pairs",
                    "extra_pairs", "metadata_mismatches", "missing_examples", "extra_examples",
                    "metadata_examples", "settings_status", "settings_differences"]
POINT_FIELDS = [*UNIT_FIELDS, "unit_status",
                *(f"{mode}_{metric}" for mode in ("greedy", "constrained") for metric in METRICS),
                "saved_single_run_greedy_ci95"]
BASELINE_EXTRA = ["pair_alignment", "reference_run", "settings_status", "settings_differences"]


def collect(source, output, source_label, jobs):
    inventory, alignment, points, pending = [], [], [], []
    references = {}
    units = [*E3, *E1]
    # Downloads are concurrent, but decoded Parquet data is processed one unit at a time.
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for unit, fetched in zip(units, pool.map(source.get, units), strict=True):
            row, aligned, point, pairs, cfg = inspect(unit, fetched)
            if unit.experiment == "e3" and row["status"] == "complete":
                references.setdefault(unit.split, (unit.run, pairs, cfg))
            if unit.split not in references:
                pending.append((unit, aligned, pairs, cfg))
            else:
                annotate(unit, aligned, pairs, cfg, references)
            inventory.append(row)
            alignment.append(aligned)
            if point:
                points.append(point)
    for item in pending:
        annotate(*item, references)

    e3, e1 = inventory[:len(E3)], inventory[len(E3):]
    for row, aligned in zip(e1, alignment[len(E3):], strict=True):
        row.update({key: aligned.get(key, "") for key in BASELINE_EXTRA})
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as staging:
        path = Path(staging)
        write_csv(path / "completeness.csv", e3, INVENTORY_FIELDS)
        write_csv(path / "baseline_inventory.csv", e1, [*INVENTORY_FIELDS, *BASELINE_EXTRA])
        write_csv(path / "metrics_long.csv", points, POINT_FIELDS)
        write_csv(path / "alignment_summary.csv", alignment, ALIGNMENT_FIELDS)
        (path / "summary.md").write_text(summary(e3, e1, alignment, references, source_label),
                                         encoding="utf-8")
        for file in path.iterdir():
            file.replace(output / file.name)
    return e3, e1, alignment


def summary(e3, e1, alignment, references, source):
    states = Counter(row["status"] for row in e3)
    lines = ["# E3 evaluation inventory", "", f"Source: {source}.", "",
             f"**{states['complete']} of {len(e3)}** E3 evaluation units are complete and valid.",
             "", "| Status | Units |", "| --- | ---: |"]
    for status in ("complete", "incomplete", "missing_files", "missing", "invalid", "inaccessible"):
        lines.append(f"| {status} | {states[status]} |")
    lines += ["", "## Completeness by condition and split", "",
              "| Condition | Val | Test | OOD |", "| --- | ---: | ---: | ---: |"]
    for condition in CONDITIONS:
        counts = [sum(r["condition"] == condition and r["split"] == split
                      and r["status"] == "complete" for r in e3) for split in SPLITS]
        lines.append(f"| {condition} | " + " | ".join(f"{n}/3" for n in counts) + " |")
    lines += ["", "## Missing, invalid, or inaccessible artifacts", ""]
    bad = [row for row in e3 if row["status"] != "complete"]
    grouped = {}
    for row in bad:
        key = (row["status"], row["missing_files"], row["issues"])
        grouped.setdefault(key, []).append(f"{row['condition']} s{row['seed']} {row['split']}")
    for (status, missing, issues), affected in grouped.items():
        detail = "; ".join(json.loads(issues))
        absent = ", ".join(json.loads(missing))
        lines.append(f"- {', '.join(affected)} ({status})."
                     + (f" Missing {absent}." if absent else "") + (f" {detail}" if detail else ""))
    if not bad:
        lines.append("All required E3 artifacts passed checks.")
    lines += ["", "## Pair alignment and evaluation settings", ""]
    mismatches = [r for r in alignment if r["pair_alignment"] == "mismatch"]
    differences = [r for r in alignment if r["settings_status"] == "different"]
    for split in SPLITS:
        cohort = [r for r in alignment if r["experiment"] == "e3" and r["split"] == split]
        ref = references[split][0] if split in references else "unavailable"
        counts = Counter(r["pair_alignment"] for r in cohort)
        lines.append(f"- {split} uses reference {ref}. {counts['aligned']} aligned, "
                     f"{counts['mismatch']} mismatched, {counts['unchecked']} unchecked.")
    for row in mismatches:
        lines.append(f"- {row['condition']} s{row['seed']} {row['split']} has "
                     f"{row['missing_pairs']} missing, {row['extra_pairs']} extra, and "
                     f"{row['metadata_mismatches']} shared IDs with changed metadata. "
                     "Representative IDs are in alignment_summary.csv.")
    for row in differences:
        keys = ", ".join(json.loads(row["settings_differences"])["different"])
        lines.append(f"- {row['condition']} s{row['seed']} {row['split']} differs for {keys}.")
    frozen = {r.get("pairs_sha256") for r in e3 if r.get("pairs_sha256")}
    if len(frozen) > 1:
        lines.append(f"- E3 reports {len(frozen)} different frozen-input hashes across its splits.")
    settings_counts = Counter(r["settings_status"] for r in alignment if r["experiment"] == "e3")
    for status in sorted(settings_counts):
        lines.append(f"- E3 settings comparison marked {settings_counts[status]} units {status}.")
    lines += ["", "## E1 Teacher and Text baselines", "",
              "Teacher s0 is one reference run. E1 uses config, metrics and predictions. "
              "Its evaluator predates the E3 completion marker. Baseline alignment compares "
              "pair IDs, both orders, prompt IDs and human labels.",
              "", "| Run | Val | Test | OOD |", "| --- | --- | --- | --- |"]
    for condition, seed in (("teacher", 0), ("text", 0), ("text", 1), ("text", 2)):
        cell = [f"{r['status']} / {r['pair_alignment']}" for r in e1
                if r["condition"] == condition and r["seed"] == seed]
        lines.append(f"| {condition} s{seed} | " + " | ".join(cell) + " |")
    for row in e1:
        if row["status"] != "complete":
            details = [*json.loads(row["missing_files"]), *json.loads(row["issues"])]
            lines.append(f"- {row['condition']} s{row['seed']} {row['split']} "
                         f"({row['status']}): {', '.join(details)}")
    legacy = sorted({key for row in e1 if row["settings_differences"]
                     for key in json.loads(row["settings_differences"])["unrecorded"]})
    if legacy:
        lines.extend(["", f"Legacy metadata leaves these settings unverified: {', '.join(legacy)}."])
    lines += ["", "## Protocol notes and Step 2 readiness", "",
              "- The E1 report and collector summarize test. BUILD_GUIDE and the E1 evaluators "
              "specify val, test and OOD artifacts, so all three splits are inventoried independently.",
              "- The formal evaluator saves 1,000-replicate single-run intervals. BUILD_GUIDE "
              "§12 specifies 2,000 replicates for final paired inference. This inventory retains "
              "only the saved intervals and seed-level points.",
              "- The reports README describes final paper artifacts. This inventory stays in the "
              "experiment directory as requested."]
    if bad or mismatches or differences or any(
        r["status"] != "complete" or r["pair_alignment"] != "aligned" for r in e1
    ) or len(frozen) > 1:
        lines.append("- Review incomplete units, pair mismatches, and recorded settings differences "
                     "before paired analysis.")
    else:
        lines.append("- No completeness or pair-alignment blocker was observed. Legacy baseline "
                     "provenance remains limited to recorded settings.")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-root", type=Path, help="read an existing local mirror instead of GCS")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    source = Local(args.local_root) if args.local_root else Cloud(HERE / "cache")
    label = f"local mirror {args.local_root}" if args.local_root else BUCKET
    e3, e1, alignment = collect(source, HERE / "outputs", label, args.jobs)
    print("E3:", dict(Counter(row["status"] for row in e3)))
    print("E1:", dict(Counter(row["status"] for row in e1)))
    print("Pair alignment:", dict(Counter(row["pair_alignment"] for row in alignment)))


if __name__ == "__main__":
    main()
