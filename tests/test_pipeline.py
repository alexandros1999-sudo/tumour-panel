"""Synthetic fixtures exercise the workflow without downloading expression data."""
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f_oneway
from threadpoolctl import threadpool_limits

from panel.dataset import align, load, partition
from panel.model import cutoff, fit, rank_features, stratified_draw, choose
from panel.challenges import stability, withheld_types, shuffled_control


class InputChecks(unittest.TestCase):
    def test_join_by_key(self):
        frame = pd.DataFrame({"a": [2, 1]}, index=["b", "a"])
        _, y, _ = align(frame, pd.Series(["A", "B"], index=["a", "b"]))
        self.assertEqual(list(y), ["B", "A"])

    def test_unmatched(self):
        with self.assertRaises(ValueError):
            align(pd.DataFrame({"a": [1]}), pd.Series(["A"], index=[2]))

    def test_invalid_values(self):
        for values in ([1, 1], [1, np.nan], [1, np.inf]):
            with self.assertRaises(ValueError):
                align(pd.DataFrame({"a": values}), pd.Series(["A", "B"]))

    def test_bad_archive(self):
        with TemporaryDirectory() as folder:
            (Path(folder) / "uci.zip").write_bytes(b"not a zip")
            with self.assertRaises(ValueError):
                load(Path(folder))

    def test_partition(self):
        y = np.repeat(list("ABC"), 60)
        splits = partition(y, 42)
        self.assertEqual(sorted(np.concatenate(splits)), list(range(len(y))))
        self.assertTrue(all(set(y[idx]) == set(y) for idx in splits))


class Modelling(unittest.TestCase):
    def setUp(self):
        self.y = np.repeat(list("ABC"), 30)
        self.x = np.random.default_rng(3).normal(size=(90, 270))
        self.x[:, 0] = 0
        for j, label in enumerate("ABC"):
            self.x[self.y == label, j+1] += 7

    def test_anova_reference(self):
        original = self.x.copy()
        order = rank_features(self.x, self.y)
        ref = f_oneway(*(self.x[self.y == lab, 1:] for lab in "ABC")).statistic
        np.testing.assert_array_equal(order, np.argsort(-ref) + 1)
        np.testing.assert_array_equal(self.x, original)

    def test_holdout_does_not_change_scaling(self):
        model = fit(self.x, self.y, 10, .1)
        before = model.scaler.mean_.copy()
        model.predict(self.x + 100)
        np.testing.assert_allclose(before, self.x[:, model.indices].mean(axis=0))
        np.testing.assert_array_equal(before, model.scaler.mean_)

    def test_insufficient_features(self):
        with self.assertRaises(ValueError):
            fit(self.x, self.y, 270, 1)

    def test_probabilities(self):
        model = fit(self.x, self.y, 10, .1)
        np.testing.assert_allclose(model.proba(self.x).sum(axis=1), 1)
        self.assertGreater(np.mean(model.predict(self.x) == self.y), .95)

    def test_inner_choice(self):
        with threadpool_limits(limits=1):
            selected, grid = choose(self.x, self.y, 9)
        self.assertEqual(len(grid), 10)
        self.assertEqual(selected["k"], 10)

    def test_stratified_counts(self):
        idx = stratified_draw(self.y, np.random.default_rng(5))
        self.assertEqual(list(np.unique(self.y[idx], return_counts=True)[1]), [30]*3)

    def test_feature_counts(self):
        rates = stability(self.x, self.y, 10, np.random.default_rng(9), 5)
        self.assertAlmostEqual(rates.sum(), 10)
        self.assertEqual(rates[0], 0)

    def test_unseen(self):
        cases = withheld_types(self.x, self.y)
        self.assertEqual(sum(r["n"] for r in cases), 90)
        self.assertTrue(all(r["withheld"] != r["common_prediction"] for r in cases))

    def test_shuffled_control(self):
        scores = shuffled_control(self.x, self.y, 7, 4)
        self.assertGreater(scores[0]["score"], np.mean([row["score"] for row in scores[1:]]))


class Coverage(unittest.TestCase):
    def test_order_statistic(self):
        p = np.array([[.9,.1],[.8,.2],[.4,.6],[.7,.3]])
        self.assertAlmostEqual(cutoff(p, [0, 0, 0, 0], .4), .3)

    def test_small_calibration(self):
        self.assertEqual(cutoff(np.array([[.9, .1]]), [0], .1), 1.)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            cutoff(np.array([]), [], .1)
