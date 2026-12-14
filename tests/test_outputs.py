"""Verify relationships among the committed aggregate results."""
import json
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent / "results"


def read(name):
    return pd.read_csv(ROOT / (name + ".csv"))


class OutputChecks(unittest.TestCase):
    def test_confusion(self):
        cm = read("confusion").set_index("actual")
        np.testing.assert_array_equal(cm.sum(axis=1), read("cohort").test)
        selected = read("comparison").set_index("model").loc["Selected"]
        self.assertEqual(np.trace(cm), selected.correct)
        self.assertAlmostEqual(np.mean(np.diag(cm) / cm.sum(axis=1)), selected.balanced_accuracy)

    def test_partition_totals(self):
        counts = read("cohort")
        self.assertEqual(counts.training.sum(), read("outer_folds").validation_n.sum())
        self.assertEqual(int(counts.iloc[:, 1:].sum().sum()), 801)

    def test_feature_stability(self):
        summary = json.loads((ROOT / "summary.json").read_text())
        self.assertEqual(len(read("features")), summary["k"])
        self.assertAlmostEqual(read("stability").selection_rate.sum(), summary["k"])

    def test_thresholds(self):
        groups = read("thresholds").groupby("withheld")
        self.assertEqual(len(groups), 5)
        for _, group in groups:
            self.assertEqual(group.threshold.tolist(), list(range(50, 101)))
            self.assertTrue(group.unknown_accepted.is_monotonic_decreasing)
            self.assertTrue(group.known_retained.is_monotonic_decreasing)
            self.assertTrue((group.known_correct <= group.known_retained).all())

    def test_embedded_counts(self):
        html = (ROOT / "explorer.html").read_text(encoding="utf-8")
        data = json.loads(html.split("const data=")[1].split(";")[0])
        for label, frame in read("thresholds").groupby("withheld"):
            self.assertEqual(data[label], frame.iloc[:, 2:].values.tolist())

    def test_conformal_totals(self):
        summary = json.loads((ROOT / "summary.json").read_text())
        by_type = read("by_type")
        self.assertEqual(sum(summary[key] for key in ["empty", "single", "multiple"]), by_type.n.sum())
        self.assertAlmostEqual(np.average(by_type.coverage, weights=by_type.n), summary["coverage"])
