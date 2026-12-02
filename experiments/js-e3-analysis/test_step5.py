"""Cross-step and render-only checks for the E3 publication bundle."""

import copy
import csv
from pathlib import Path
import tempfile
import unittest

from PIL import Image

import step5_report as report


class Step5Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = report.HERE / "outputs"
        cls.data, cls.hashes = report.load(cls.root)

    def test_saved_statistics_and_table_dimensions(self):
        self.assertEqual(report.validate(self.data), "4")
        self.assertEqual([len(x) for x in report.tables(self.data)], [8, 36, 54, 21, 63])

    def test_single_teacher_has_no_sample_sd(self):
        teacher = next(r for r in report.tables(self.data)[0] if r["condition"] == "teacher")
        self.assertEqual(teacher["n_seeds"], 1)
        self.assertTrue(all(teacher[f"{m}_sample_sd"] == "" for m in report.METRICS))

    def test_selection_ignores_test_and_breaks_exact_ties(self):
        rows = copy.deepcopy(self.data["seed"])
        rows["test", "soft-t1", "A"]["mean"] = "1.0"
        self.assertEqual(report.val_selection(rows), "4")
        for temp in ("1", "2", "4"):
            rows["val", f"soft-t{temp}", "A"]["mean"] = ".75"
        self.assertEqual(report.val_selection(rows), "1")

    def test_matched_agreement_verdicts_and_scopes(self):
        _, _, _, primary, robustness = report.tables(self.data)
        verdict = {(r["split"], r["recipe"]): r for r in primary}
        for split in ("val", "test"):
            for recipe in ("swapfilter", "strat-swapsize"):
                self.assertEqual(verdict[split, recipe]["match_status"], "matched")
                self.assertEqual(verdict[split, recipe]["frontier_improvement"], "True")
        self.assertEqual(verdict["test", "text"]["match_status"], "inferior")
        self.assertFalse(any(r["frontier_improvement"] == "True" for r in primary if r["split"] == "ood"))
        self.assertEqual({r["scope"] for r in robustness}, {"ROBUSTNESS"})
        self.assertTrue(all(not r["frontier_improvement"] for r in robustness))
        altered = dict(primary[0], frontier_improvement="True")
        with self.assertRaisesRegex(ValueError, "Invalid frontier"):
            report.verify_match(altered, "PRIMARY")
        for split in report.SPLITS:
            self.assertEqual([v[-1] for v in report.h3_verdicts(self.data, split)], ["matched"] * 3)

    def test_uncertainty_labels_and_units(self):
        tables = report.table_markdown(report.tables(self.data), "4")
        self.assertIn("sample SD", tables[0][1])
        self.assertIn("Rates are fractions", tables[0][1])
        self.assertIn("paired 95% prompt-bootstrap CIs", tables[2][1])
        self.assertIn("5th–95th percentile", tables[3][1])
        self.assertIn("Robustness", tables[4][0])
        self.assertIn("percentage points", (report.OUTPUT / "step5_validation.md").read_text())

    def test_rejects_missing_and_inconsistent_sources(self):
        with tempfile.TemporaryDirectory(dir=report.HERE) as directory:
            with self.assertRaises(FileNotFoundError):
                report.load(Path(directory))
        broken = copy.deepcopy(self.data)
        broken["h3"]["test", "text", "A"]["ci95_low"] = "-1"
        with self.assertRaisesRegex(ValueError, "H3 differs"):
            report.validate(broken)

    def test_figures_cite_saved_sources_and_have_300_dpi(self):
        for file, source in report.FIGURES:
            with self.subTest(file=file), Image.open(report.OUTPUT / file) as image:
                self.assertEqual(image.format, "PNG")
                self.assertAlmostEqual(image.info["dpi"][0], 300, places=2)
                self.assertEqual(image.info["Description"], f"Saved statistics: {source}")
            self.assertTrue(set(source.split("; ")) <= set(self.hashes))

    def test_axes_contain_every_saved_interval_and_point(self):
        for key, bounds in (("h3", (-.36, .13)), ("interactions", (-.06, .06))):
            for row in self.data[key].values():
                lo, hi = report.interval(row)
                self.assertLessEqual(bounds[0], lo)
                self.assertGreaterEqual(bounds[1], hi)
        for row in self.data["frontier"].values():
            if row["aggregation"] in ("seed_mean", "single_reference"):
                self.assertTrue(.53 <= float(row["A"]) <= .86)
                self.assertTrue(0 <= float(row["abs_B_pos"]) <= .34)

    def test_exported_csvs_and_existing_outputs_stay_unchanged(self):
        for name, expected in zip(report.TABLE_NAMES, report.tables(self.data), strict=True):
            with (report.OUTPUT / f"{name}.csv").open(newline="") as stream:
                self.assertEqual(list(csv.DictReader(stream)),
                                 [{key: str(val) for key, val in row.items()} for row in expected])
        before = {p.name: p.read_bytes() for p in report.OUTPUT.iterdir()}
        with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
            report.build()
        self.assertEqual(before, {p.name: p.read_bytes() for p in report.OUTPUT.iterdir()})
        self.assertEqual(self.hashes, report.load(self.root)[1])


if __name__ == "__main__":
    unittest.main()
