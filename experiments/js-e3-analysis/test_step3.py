"""Offline tests for Step 3 selection, binning, interactions, and partial results."""

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import step3_analysis as analysis


class Step3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.implementation, _ = analysis.frozen_implementation()

    def seeds(self, a=(0.55, 0.61, 0.62)):
        return {(split, f"soft-t{t}", "A"): {
            "split": split, "condition": f"soft-t{t}", "metric": "A", "mean": str(value),
            "n_seeds": "3", "status": "ok", "s0": str(value), "s1": str(value),
            "s2": str(value), "sample_sd": "0",
        } for split, values in (("val", a), ("test", (0.99, 0.7, 0.6)))
                for t, value in zip(analysis.TEMPERATURES, values)}

    def test_val_only_and_exact_tie(self):
        self.assertEqual(analysis.select_temperature(self.seeds()), 4)
        self.assertEqual(analysis.select_temperature(self.seeds((0.5, 0.7, 0.7))), 2)

    def test_missing_val_seed_blocks_selection(self):
        seeds = self.seeds()
        seeds["val", "soft-t4", "A"]["n_seeds"] = "2"
        with self.assertRaisesRegex(ValueError, "three-seed Val A for soft-t4"):
            analysis.select_temperature(seeds)

    def test_assignment_at_boundaries(self):
        actual = analysis.verify_bins([0.4, 0.5, 0.59, 0.6], {"cut_points": [0.5, 0.6]},
                                      "ood", self.implementation)
        np.testing.assert_array_equal(actual, ["low", "mid", "mid", "high"])

    def test_same_frozen_val_thresholds_on_test(self):
        metadata = {"cut_points": [0.5, 0.6], "n_val_pairs": 4,
                    "val_bin_counts": {"low": 1, "mid": 1, "high": 2}}
        analysis.verify_bins([0.4, 0.5, 0.6, 0.7], metadata, "val", self.implementation)
        with patch.object(self.implementation, "fit_tercile_cuts",
                          side_effect=AssertionError("Test refit")):
            result = analysis.verify_bins([0.7, 0.72, 0.9, 0.95], metadata,
                                          "test", self.implementation)
        np.testing.assert_array_equal(result, ["high"] * 4)

    def test_content_average_precedes_max(self):
        pres = pd.DataFrame(dict(pair_id=["p"] * 2, prompt_id=["q"] * 2, order=["XY", "YX"],
                                 lp_a=np.log([0.98, 0.98]), lp_b=np.log([0.01, 0.01]),
                                 lp_c=np.log([0.01, 0.01]), constrained_slot=["FIRST"] * 2))
        scored = self.implementation.teacher_confidence(pres)
        self.assertAlmostEqual(scored["conf"].iloc[0], 0.495)
        self.assertFalse(scored["swap_consistent"].iloc[0])

    def test_missing_and_ambiguous_confidence_metadata(self):
        with tempfile.TemporaryDirectory(dir=analysis.step1.HERE) as directory:
            path = Path(directory) / "conf_bins.json"
            with self.assertRaisesRegex(ValueError, "missing frozen confidence artifact"):
                analysis.load_thresholds(path)
            path.write_text(json.dumps(dict(definition="average the per-order maximum")))
            with self.assertRaisesRegex(ValueError, "ambiguous frozen definition"):
                analysis.load_thresholds(path)

    def test_aligned_pairs_require_same_prompt_and_labels(self):
        unit = analysis.step1.E3[0]
        pairs = pd.DataFrame({"pair_id": ["p"], "prompt_id": ["q"], "h": ["X"]})
        counts = {"observed_pairs": "1", "observed_prompt_clusters": "1"}
        analysis.stats.align_pairs(unit, pairs, {"p": ("q", "X")}, counts)
        for ref in ({"p": ("r", "X")}, {"p": ("q", "Y")}, {"other": ("q", "X")}):
            with self.subTest(ref=ref), self.assertRaisesRegex(ValueError, "misaligned"):
                analysis.stats.align_pairs(unit, pairs, ref, counts)

    def test_interaction_formula_and_seed_sd(self):
        values = analysis.interaction(np.array([0.3, 0.4, 0.5]), 0.2, 0.2, 0.1)
        result = analysis.stats.summarize_seeds(values)
        np.testing.assert_allclose(values, [0.0, 0.1, 0.2], atol=1e-15)
        self.assertAlmostEqual(result["mean"], 0.1)
        self.assertAlmostEqual(result["sample_sd"], 0.1)

    def synthetic_confidence(self, groups):
        pair_ids = np.array(["p0", "p1", "p2", "p3"])
        prompts = [f"q{i}" for i in groups]
        mapping = {pair: (prompt, "X") for pair, prompt in zip(pair_ids, prompts)}
        teacher = (pair_ids, mapping, np.array(["low", "high"] * 2), 2, np.asarray(groups))
        def load(unit, *_args):
            verdicts = ([("FIRST", "FIRST"), ("SECOND", "SECOND")] * 2
                        if unit.experiment == "e3" else [("FIRST", "SECOND")] * 4)
            rows = [(pair, order, prompt, "X", slot)
                    for pair, prompt, verdict in zip(pair_ids, prompts, verdicts)
                    for order, slot in zip(("XY", "YX"), verdict)]
            frame = pd.DataFrame(rows, columns=analysis.step1.KEYS)
            return analysis.stats.metrics.pair_table(frame), mapping, {}
        with patch.object(analysis, "pair_inputs", side_effect=load):
            return analysis.split_confidence(None, "test", 4, teacher, None,
                                             np.random.default_rng(0), 100)

    def test_paired_prompt_bootstrap_shares_draws_across_bins_and_seeds(self):
        bins, rows = self.synthetic_confidence([0, 0, 1, 1])
        self.assertEqual(len(bins), 42)
        bias, agreement = rows
        self.assertEqual((bias["low_effect"], bias["high_effect"]), (1, -1))
        self.assertEqual((bias["interaction"], bias["ci95_low"], bias["ci95_high"]), (2, 2, 2))
        self.assertEqual(bias["interaction_seed_sd"], 0)
        self.assertEqual(agreement["interaction"], 0)
        self.assertEqual(bias["valid_replicates"], 100)

    def test_empty_bins_are_counted_and_ci_left_blank(self):
        _, rows = self.synthetic_confidence([0, 1, 0, 1])
        for row in rows:
            self.assertEqual(row["status"], "undefined_replicates")
            self.assertEqual(row["ci95_low"], "")
            self.assertGreater(row["empty_low_replicates"], 0)
            self.assertGreater(row["empty_high_replicates"], 0)

    def test_missing_control_does_not_hide_available_results(self):
        key = ("test", "swapfilter", "text", "A")
        points = {key: {**dict.fromkeys(analysis.PAIRED_FIELDS, "0.1"), "status": "ok"}}
        rows = list(analysis.h3_rows(points))
        available = [r for r in rows if r["status"] == "complete"]
        self.assertEqual(len(rows), 45)
        self.assertEqual(len(available), 1)
        self.assertEqual(available[0]["difference_s2"], "0.1")
        missing = next(r for r in rows if r["right"] == "strat-swapsize")
        self.assertEqual(missing["status"], "blocked")
        self.assertIn("paired_comparisons.csv: missing", missing["issue"])

    def test_missing_metadata_leaves_independent_outputs(self):
        with tempfile.TemporaryDirectory(dir=analysis.step1.HERE) as directory:
            path = Path(directory)
            entries = list(self.seeds().values())
            with (path / "seed_summary.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, list(entries[0]))
                writer.writeheader()
                writer.writerows(entries)
            selected, bins, interactions, h3 = analysis.run(path, path, path / "absent.json", 100, 0)
            self.assertEqual(selected, 4)
            self.assertEqual(len(h3), 45)
            self.assertTrue(all(r["status"] == "blocked" for r in bins + interactions))
            self.assertIn(analysis.CONF_URI, interactions[0]["issue"])
            self.assertTrue((path / "step3_summary.md").is_file())


if __name__ == "__main__":
    unittest.main()
