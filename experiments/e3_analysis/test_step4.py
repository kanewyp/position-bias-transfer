"""Offline tests for the matched-agreement rule and all Step 4 checks."""

from fractions import Fraction
import unittest

import numpy as np
import pandas as pd

import step4_sensitivity as sensitivity

stats = sensitivity.stats


def frame(verdicts):
    return pd.DataFrame([
        (f"p{i}", str(order), f"q{i // 2}", "X", verdict)
        for i, pair in enumerate(verdicts)
        for order, verdict in zip(sensitivity.core.ORDERS, pair, strict=True)
    ], columns=sensitivity.step1.KEYS)


def pairs(verdicts):
    return stats.metrics.pair_table(frame(verdicts))


class Step4Tests(unittest.TestCase):
    def test_strict_agreement_threshold(self):
        classify = sensitivity.classify
        self.assertEqual(classify(-0.02, 0, 0), (False, True, "inconclusive"))
        self.assertEqual(classify(np.nextafter(-0.02, 0), 0, 0), (True, True, "matched"))
        self.assertEqual(classify(-0.05, -0.021, 0), (False, True, "inferior"))
        self.assertEqual(classify("", 0, 0), (None, None, "undefined"))

    def test_one_sided_exact_coverage_limit(self):
        classify = sensitivity.classify
        for gap in (Fraction(3, 100), Fraction(-3, 100), 0.10):
            with self.subTest(gap=gap):
                self.assertEqual(classify(0, 0.01, gap), (True, True, "matched"))
        self.assertEqual(classify(0, 0.01, Fraction(-31, 1000)), (True, False, "abstains_more"))
        student = {seed: {sensitivity.COVERAGE: .87} for seed in stats.SEEDS}
        gap = sensitivity.coverage_gap(student, {sensitivity.COVERAGE: .9}, stats.SEEDS, 100)
        self.assertEqual(gap, Fraction(-3, 100))

    def test_paired_90_percent_endpoints(self):
        points = np.linspace(-0.04, 0.06, 101)
        bounds = stats.summarize_bootstrap(points, 0.01)
        self.assertAlmostEqual(bounds["ci90_two_sided_low"], -0.035)
        self.assertAlmostEqual(bounds["ci90_two_sided_high"], 0.055)

    def test_same_prompt_draws_cancel_identical_teacher_and_student(self):
        predictions = pairs([("FIRST", "SECOND"), ("FIRST", "FIRST"), ("SECOND", "FIRST")])
        prof = sensitivity.profile({("teacher", 0): predictions, ("text", 0): predictions},
                                   np.random.default_rng(0), 40)
        _, draws, _, clusters = prof
        self.assertEqual(clusters, 2)
        self.assertGreater(np.ptp(draws["teacher", 0][:, stats.COMPARISON_METRICS.index("A")]), 0)
        np.testing.assert_array_equal(draws["teacher", 0], draws["text", 0])

    def test_forced_ab_uses_scores_and_tie_break(self):
        pres = frame([("TIE", "INVALID"), ("TIE", "FIRST")])
        pres["lp_a"], pres["lp_b"] = [-1, -3, -5, -7], [-1, -2, -6, -6]
        scored, ties = sensitivity.forced_ab(pres)
        self.assertEqual(ties, 1)
        self.assertEqual(scored["v_xy"].tolist(), ["FIRST", "FIRST"])
        self.assertEqual(scored["v_yx"].tolist(), ["SECOND", "SECOND"])
        self.assertEqual(stats.metrics.metrics_from_pairs(scored)[sensitivity.COVERAGE], 1)
        with self.assertRaisesRegex(ValueError, "lack lp_a/lp_b"):
            sensitivity.forced_ab(pres.drop(columns="lp_b"))
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            sensitivity.forced_ab(pres.assign(lp_b=np.nan))

    def test_teacher_decisive_subset_is_shared(self):
        teacher = pairs([("FIRST", "SECOND"), ("TIE", "FIRST"), ("INVALID", "FIRST")])
        student = pairs([("TIE", "SECOND"), ("FIRST", "FIRST"), ("FIRST", "SECOND")])
        mask = sensitivity.teacher_decisive(teacher)
        np.testing.assert_array_equal(mask, [True, False, False])
        point, _, count, _ = sensitivity.profile(
            {("teacher", 0): teacher.loc[mask], ("text", 0): student.loc[mask]},
            np.random.default_rng(2), 10)
        self.assertEqual(count, 1)
        self.assertEqual(point["teacher", 0]["A"], 1)
        self.assertEqual(point["text", 0][sensitivity.COVERAGE], 0)

    def test_b_cond_excludes_ties_and_invalid_pairs(self):
        table = pairs([("FIRST", "TIE"), ("FIRST", "SECOND"), ("INVALID", "SECOND")])
        point, _, _, _ = sensitivity.profile({("teacher", 0): table},
                                             np.random.default_rng(5), 20, conditional=True)
        self.assertEqual(stats.metrics.metrics_from_pairs(table)["B_pos"], .25)
        self.assertAlmostEqual(point["teacher", 0]["B_pos"], 1 / 3)
        invalid = pairs([("TIE", "TIE"), ("INVALID", "SECOND")])
        point, draws, _, _ = sensitivity.profile({("teacher", 0): invalid},
                                                 np.random.default_rng(5), 10, conditional=True)
        self.assertTrue(np.isnan(point["teacher", 0]["B_pos"]))
        self.assertTrue(np.isnan(draws["teacher", 0][:, 0]).all())

    def test_tie_neutral_agreement_and_frontier_gate(self):
        # The Teacher ties where the student picks the winner: A favours the student, A_half does not.
        teacher = pairs([("FIRST", "SECOND"), ("TIE", "TIE")])
        student = pairs([("FIRST", "SECOND"), ("FIRST", "SECOND")])
        tables = {("teacher", 0): teacher, **{
            (condition, seed): student for condition in sensitivity.STUDENTS for seed in stats.SEEDS
        }}
        prof = sensitivity.profile(tables, np.random.default_rng(0), 10)
        row = next(sensitivity.comparison_rows("val", sensitivity.PRIMARY, prof, 10, 0))
        self.assertEqual(row["delta_A"], 0.5)
        self.assertEqual(row["delta_A_half"], 0.25)
        self.assertEqual(row["scope"], "PRIMARY")
        self.assertEqual(row["match_status"], "matched")
        self.assertEqual(row["matched_bias_status"], "lower_bias_not_supported")
        self.assertFalse(row["frontier_improvement"])
        check = next(sensitivity.comparison_rows("val", "B_cond", prof, 10, 0))
        self.assertEqual((check["scope"], check["frontier_improvement"]), ("ROBUSTNESS", ""))

    def test_check_ignores_line_endings_only(self):
        crlf = sensitivity.csv_text([{"a": 1}], ["a"]).encode()
        self.assertIn(b"\r\n", crlf)
        self.assertTrue(sensitivity.same_text(crlf.replace(b"\r\n", b"\n"), crlf))
        self.assertFalse(sensitivity.same_text(b"a\n2\n", crlf))


if __name__ == "__main__":
    unittest.main()
