import unittest
import numpy as np
from benchmark import (threshold, generate, cqr_scores, metrics,
                       evaluate, sorted_bounds)

class TestConformal(unittest.TestCase):
    def test_corrected_rank(self):
        self.assertEqual(threshold(np.arange(1, 10), .2), 8)
    def test_small_calibration(self):
        self.assertTrue(np.isinf(threshold([1, 2], .1)))
    def test_invalid_alpha(self):
        for a in [0, 1, -1]:
            with self.assertRaises(ValueError):
                threshold([1, 2], a)
    def test_signed_scores(self):
        np.testing.assert_allclose(cqr_scores([0, 0], [2, 2], [1, 3]), [-1, 1])
    def test_crossing(self):
        low, high = sorted_bounds(np.array([2., 0.]), np.array([1., 3.]))
        np.testing.assert_allclose(low, [1, 0])
        np.testing.assert_allclose(high, [2, 3])
    def test_metrics_empty_interval(self):
        m = metrics(np.array([0., 0.]), np.array([0., 1.]), np.array([0., -1.]))
        self.assertEqual(m["coverage"], .5)
        self.assertEqual(m["width"], 0.)
        self.assertEqual(m["empty_rate"], .5)
    def test_determinism(self):
        a = generate(np.random.default_rng(10), 25)
        b = generate(np.random.default_rng(10), 25)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
    def test_integration(self):
        rows = evaluate(7, n_train=320, n_cal=240, n_test=400)
        self.assertEqual(len(rows), 9)
        for r in rows:
            self.assertTrue(0 <= r["coverage"] <= 1)
            self.assertGreaterEqual(r["width"], 0)
            self.assertGreater(r["high_noise_n"], 0)
            self.assertGreater(r["low_noise_n"], 0)

if __name__ == "__main__":
    unittest.main()
