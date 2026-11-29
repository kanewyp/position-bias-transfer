"""Offline tests for Step 2 statistics and validation."""

import itertools
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

import step2_statistics as stats
from posbias import core, metrics


def table(verdicts, humans=("X", "X", "Y"), prompts=("q1", "q1", "q2")):
    rows = []
    for i, (pair, human, prompt) in enumerate(zip(verdicts, humans, prompts, strict=True)):
        for order, slot in zip(core.ORDERS, pair, strict=True):
            rows.append(dict(pair_id=f"p{i:03}", prompt_id=prompt, order=str(order),
                             human_label=human, greedy_slot=slot))
    return metrics.pair_table(pd.DataFrame(rows))


def totals(pairs):
    prompts, groups = np.unique(pairs["prompt_id"], return_inverse=True)
    return stats.cluster_totals(pairs, groups, len(prompts), {})


class StatisticsTests(unittest.TestCase):
    def setUp(self):
        self.unit = stats.step1.E3[0]
        self.first = table([("FIRST", "FIRST")] * 3)
        self.perfect = table([("FIRST", "SECOND"), ("FIRST", "SECOND"), ("SECOND", "FIRST")])

    def test_mean_and_sample_sd(self):
        summary = stats.summarize_seeds([1, 2, 3])
        self.assertEqual(summary, dict(mean=2.0, sample_sd=1.0, status="ok"))

    def test_teacher_has_one_value_and_no_sd(self):
        points = {(condition, seed): metrics.metrics_from_pairs(self.first)
                  for condition in stats.CONDITIONS
                  for seed in ((0,) if condition == "teacher" else stats.SEEDS)}
        rows = [r for r in stats.seed_rows("test", points) if r["condition"] == "teacher"]
        self.assertTrue(all(r["n_seeds"] == 1 and r["sample_sd"] == "" for r in rows))
        self.assertTrue(all("s1" not in r and "s2" not in r for r in rows))

    def test_pair_and_cluster_alignment(self):
        counts = {"observed_pairs": "3", "observed_prompt_clusters": "2"}
        reference = stats.align_pairs(self.unit, self.first, None, counts)
        self.assertEqual(reference["p001"], ("q1", "X"))
        stats.align_pairs(self.unit, self.perfect, reference, counts)
        wrong_prompt = self.perfect.copy()
        wrong_prompt.loc[1, "prompt_id"] = "q2"
        with self.assertRaisesRegex(ValueError, "misaligned.*metadata_examples"):
            stats.align_pairs(self.unit, wrong_prompt, reference, counts)

    def test_same_draws_for_compared_models(self):
        varied = totals(table([("FIRST", "FIRST"), ("FIRST", "FIRST"), ("SECOND", "SECOND")]))
        draws = stats.bootstrap([varied, varied], np.random.default_rng(0), 100)
        self.assertGreater(np.ptp(draws[:, 0, 0]), 0)
        np.testing.assert_array_equal(draws[:, 0, :], draws[:, 1, :])

    def test_repeat_clusters_keep_every_pair(self):
        rng = Mock()
        rng.integers.return_value = np.array([[0, 0], [0, 1], [1, 1]])
        weights, = stats.cluster_weights(rng, 2, 3)
        np.testing.assert_array_equal(weights, [[2, 0], [1, 1], [0, 2]])
        pairs = table([("FIRST", "FIRST"), ("FIRST", "FIRST"), ("SECOND", "SECOND")])
        drawn = stats.evaluate_totals(weights @ totals(pairs))
        np.testing.assert_allclose(drawn[:, 0], [1, 1 / 3, -1])

    def test_known_contrast_sign_and_interval(self):
        samples = stats.bootstrap([totals(self.first), totals(self.perfect)],
                                  np.random.default_rng(2), 100)
        diff = samples[:, 0, :] - samples[:, 1, :]
        self.assertEqual(stats.summarize_bootstrap(diff[:, 0], 1)["ci95_low"], 1)
        self.assertEqual(stats.summarize_bootstrap(diff[:, 0], 1)["ci95_high"], 1)
        np.testing.assert_array_equal(diff[:, 3], -0.5)
        self.assertEqual(stats.summarize_bootstrap(-diff[:, 0], -1)["ci95_high"], -1)

    def test_two_sided_percentiles(self):
        result = stats.summarize_bootstrap(np.arange(101), 50)
        self.assertEqual((result["ci95_low"], result["ci95_high"]), (2.5, 97.5))

    def test_two_definitions_of_90_percent_lower_bound(self):
        result = stats.summarize_bootstrap(np.arange(101), 50)
        self.assertEqual(result["ci90_two_sided_low"], 5)
        self.assertEqual(result["lower90_one_sided"], 10)

    def test_absolute_bias_is_after_aggregation(self):
        pairs = table([("FIRST", "FIRST"), ("SECOND", "SECOND"), ("TIE", "TIE")])
        both = stats.evaluate_totals(totals(pairs).sum(axis=0))
        self.assertEqual(both[0], 0)
        self.assertEqual(both[1], 0)
        negative = stats.evaluate_totals(totals(self.first).sum(axis=0))
        self.assertEqual(negative[1], 1)

    def test_undefined_replicates_reported_without_dropping(self):
        pairs = table([("FIRST", "FIRST"), ("FIRST", "FIRST"), ("TIE", "TIE")])
        scores = stats.evaluate_totals(np.array([[0, 2], [2, 0]]) @ totals(pairs))
        self.assertTrue(np.isnan(scores[0, 2]))
        result = stats.summarize_bootstrap(scores[:, 2], 1)
        self.assertEqual(result["status"], "undefined_replicates")
        self.assertEqual((result["valid_replicates"], result["undefined_replicates"]), (1, 1))
        self.assertEqual(result["ci95_low"], "")
        self.assertEqual(stats.summarize_seeds([1, np.nan, 2])["mean"], "")

    def test_deterministic_rng(self):
        arrays = [totals(self.first), totals(self.perfect)]
        a = stats.bootstrap(arrays, np.random.default_rng(888), 211)
        b = stats.bootstrap(arrays, np.random.default_rng(888), 211)
        np.testing.assert_array_equal(a, b)

    def test_missing_or_misaligned_predictions(self):
        with tempfile.TemporaryDirectory(dir=stats.step1.HERE) as temp:
            with patch.object(stats.step1, "gcloud") as gc:
                with self.assertRaisesRegex(ValueError, "cache missing"):
                    stats.load_pairs(self.unit, {"object_generations":
                                     '{"presentations.parquet":"123"}'}, Path(temp), False)
                gc.assert_not_called()
        counts = {"observed_pairs": "3", "observed_prompt_clusters": "2"}
        reference = stats.align_pairs(self.unit, self.first, None, counts)
        other = self.perfect.copy()
        other.loc[2, "pair_id"] = "unmatched"
        with self.assertRaisesRegex(ValueError, "misaligned.*unmatched"):
            stats.align_pairs(self.unit, other, reference, counts)

    def test_weighted_counts_match_shared_definition_for_all_states(self):
        states = list(itertools.product(("X", "Y", "TIE"), list(core.Slot), list(core.Slot)))
        pairs = table([(str(x), str(y)) for _, x, y in states], [h for h, _, _ in states],
                      [f"q{i // 5}" for i in range(len(states))])
        prompts = np.unique(pairs["prompt_id"])
        draws = np.random.default_rng(9).integers(len(prompts), size=(25, len(prompts)))
        for picked in draws:
            multiplicity = np.bincount(picked, minlength=len(prompts))
            optimized = stats.evaluate_totals(multiplicity @ totals(pairs))
            repeated = pd.concat([pairs.loc[pairs["prompt_id"] == prompts[k]] for k in picked])
            direct = metrics.metrics_from_pairs(repeated)
            np.testing.assert_allclose(optimized, [direct[k] for k in stats.COMPARISON_METRICS])


if __name__ == "__main__":
    unittest.main()
