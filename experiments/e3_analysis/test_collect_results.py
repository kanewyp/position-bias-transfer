"""Offline fixtures for the Step 1 collector."""

import csv
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

import collect_results as c


class CollectorTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=c.HERE)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.unit = c.E3[0]

    def write_unit(self, unit=None, swap_pair=False, change=None):
        unit = unit or self.unit
        target = self.root / unit.prefix
        target.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame({
            "pair_id": ["p1", "p1", "extra" if swap_pair else "p2", "extra" if swap_pair else "p2"],
            "order": ["XY", "YX"] * 2, "prompt_id": ["q1", "q1", "q2", "q2"],
            "human_label": ["X", "X", "Y", "Y"], "split": unit.split,
            "greedy_slot": ["FIRST", "SECOND", "FIRST", "TIE"],
            "constrained_slot": ["FIRST", "SECOND", "FIRST", "TIE"],
            "lp_a": -1.0, "lp_b": -2.0, "lp_c": -3.0, "scoring_method": "topk",
        })
        saved = {"greedy": c.metrics.compute_metrics(frame),
                 "constrained": c.metrics.compute_metrics(frame, "constrained_slot"),
                 "greedy_ci95": {"A": [0.1, 0.9]}}
        cfg = dict(condition=unit.condition, seed=unit.seed, split=unit.split, model=c.STUDENT,
                   backend="vllm", limit_pairs=None, pairs_sha256="a" * 64, adapter_sha256="b" * 64,
                   prompt_version=c.core.PROMPT_VERSION, n_boot=1000, max_model_len=2064,
                   n_pairs=2, n_prompt_clusters=2, n_decisive_human_pairs=2, development_only=False)
        cfg.update(change or {})
        (target / "config.json").write_text(json.dumps(cfg))
        (target / "metrics.json").write_text(json.dumps(saved))
        frame.to_parquet(target / "presentations.parquet")
        self.write_marker(target)
        return target

    def write_marker(self, target):
        cfg = c.read_json(target / "config.json")
        (target / "complete.json").write_text(json.dumps({
            "identity": {key: cfg[key] for key in c.IDENTITY},
            "outputs": {name: c.sha256(target / name) for name in c.PAYLOAD},
        }))

    def inspect(self):
        return c.inspect(self.unit, c.Local(self.root).get(self.unit))

    def test_valid(self):
        self.write_unit()
        row, aligned, points, pairs, _ = self.inspect()
        self.assertEqual(row["status"], "complete")
        self.assertEqual(aligned["observed_pairs"], 2)
        self.assertEqual(len(pairs), 2)
        self.assertIn("saved_single_run_greedy_ci95", points)

    def test_missing_artifact_and_marker(self):
        target = self.write_unit()
        (target / "config.json").unlink()
        row, *_ = self.inspect()
        self.assertEqual(row["status"], "missing_files")
        self.assertEqual(json.loads(row["missing_files"]), ["config.json"])
        self.write_unit()
        (target / "complete.json").unlink()
        self.assertEqual(self.inspect()[0]["status"], "incomplete")

    def test_malformed_json(self):
        target = self.write_unit()
        (target / "metrics.json").write_text("{bad")
        row, _, point, *_ = self.inspect()
        self.assertEqual(row["status"], "invalid")
        self.assertIn("SHA-256 mismatch", row["issues"])
        self.assertEqual(point["unit_status"], "invalid")

    def test_wrong_identity(self):
        for key, value in (("condition", "text"), ("seed", 2), ("split", "ood")):
            with self.subTest(key=key):
                self.write_unit(change={key: value})
                row, *_ = self.inspect()
                self.assertEqual(row["status"], "invalid")
                self.assertIn(f"config.json: {key}", row["issues"])

    def test_marker_identity_mismatch(self):
        target = self.write_unit()
        marker = c.read_json(target / "complete.json")
        marker["identity"]["seed"] = 2
        (target / "complete.json").write_text(json.dumps(marker))
        self.assertIn("identity differs from config for seed", self.inspect()[0]["issues"])

    def test_duplicate_key(self):
        target = self.write_unit()
        path = target / "presentations.parquet"
        frame = pd.read_parquet(path)
        pd.concat([frame, frame.iloc[:1]], ignore_index=True).to_parquet(path)
        row, aligned, *_ = self.inspect()
        self.assertEqual(row["status"], "invalid")
        self.assertEqual(aligned["duplicate_key_rows"], 2)

    def test_missing_order(self):
        target = self.write_unit()
        path = target / "presentations.parquet"
        pd.read_parquet(path).iloc[:-1].to_parquet(path)
        self.assertEqual(self.inspect()[1]["bad_order_pairs"], 1)

    def test_mismatched_pairs(self):
        self.write_unit()
        second = c.Unit("e3", "soft-t2", 0, "val")
        self.write_unit(second, swap_pair=True)
        _, _, rows = c.collect(c.Local(self.root), self.root / "output", "fixture", 2)
        row = next(row for row in rows if row["condition"] == "soft-t2" and row["split"] == "val")
        self.assertEqual(row["pair_alignment"], "mismatch")
        self.assertEqual(json.loads(row["extra_examples"]), ["extra"])
        self.assertEqual(json.loads(row["missing_examples"]), ["p2"])

    def test_missing_and_inaccessible_baseline(self):
        teacher = c.E1[0]
        self.assertEqual(c.inspect(teacher, c.Local(self.root).get(teacher))[0]["status"], "missing")
        failure = subprocess.CompletedProcess([], 1, "", "403 permission denied")
        with patch.object(c, "gcloud", return_value=failure):
            source = c.Cloud(self.root)
            row, *_ = c.inspect(teacher, source.get(teacher))
        self.assertEqual(row["status"], "inaccessible")
        self.assertEqual(json.loads(row["missing_files"]), [])

    def test_invalid_metric_keys(self):
        target = self.write_unit()
        path = target / "metrics.json"
        data = c.read_json(path)
        data["greedy"]["A"] = "bad"
        del data["greedy"]["F_flip"]
        path.write_text(json.dumps(data))
        self.write_marker(target)
        row, *_ = self.inspect()
        self.assertIn("greedy.A", row["issues"])
        self.assertIn("greedy.F_flip", row["issues"])

    def test_csv_structure(self):
        self.write_unit()
        output = self.root / "output"
        c.collect(c.Local(self.root), output, "fixture", 1)
        expected = {"completeness.csv": (54, c.INVENTORY_FIELDS),
                    "baseline_inventory.csv": (12, [*c.INVENTORY_FIELDS, *c.BASELINE_EXTRA]),
                    "alignment_summary.csv": (66, c.ALIGNMENT_FIELDS),
                    "metrics_long.csv": (1, c.POINT_FIELDS)}
        for name, (count, fields) in expected.items():
            with (output / name).open(newline="") as file:
                reader = csv.DictReader(file)
                self.assertEqual(reader.fieldnames, fields)
                self.assertEqual(len(list(reader)), count)


if __name__ == "__main__":
    unittest.main()
