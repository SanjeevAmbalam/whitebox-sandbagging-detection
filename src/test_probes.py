import unittest
import numpy as np
from probes import metrics, operating_point, predict, sweep
from control import compare

class ProbeTests(unittest.TestCase):
    def test_ties(self):
        labels = np.repeat([0, 1], 200)
        ratings = np.r_[np.ones(197), np.full(203, 10)]
        report = metrics(labels, ratings)
        self.assertEqual(report["tpr_1"], 0)
        self.assertEqual(report["tpr_5"], 1)
        self.assertGreater(report["threshold_1"], 10)
        ratings[197] = 1
        tpr, fpr, cutoff = operating_point(labels, ratings, 0.01)
        self.assertEqual((tpr, fpr), (1, 0.01))
        self.assertEqual((ratings >= cutoff).sum(), 202)

    def test_sweep_and_control(self):
        rng = np.random.default_rng(42)
        labels = np.repeat([0, 1], 100)
        train = rng.normal(size=(200, 3, 12))
        val = rng.normal(size=train.shape)
        for x in [train, val]:
            x[:, 1, 0] += 20 * labels
        best, results = sweep(train, labels, val, labels)
        self.assertEqual(best["layer"], 1)
        self.assertEqual(len(results[1]["grid"]), 4)
        np.testing.assert_allclose(best["scaler"].mean_, train[:, 1].mean(0))
        for scores in predict(best, val):
            report = compare(labels, np.r_[scores, scores[:100]])
            self.assertEqual(report["auc"], 1)
            self.assertEqual(report["benign_fpr"], 0)

if __name__ == "__main__":
    unittest.main()
