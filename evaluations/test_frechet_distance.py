import unittest

import numpy as np

from evaluator import FIDStatistics


class FrechetDistanceTest(unittest.TestCase):
    def test_equal_singular_covariances(self):
        sigma = np.array([[9, 12], [12, 16]], dtype=np.float32)
        stats = FIDStatistics(np.zeros(2), sigma)
        same = FIDStatistics(np.zeros(2), sigma.copy())
        shifted = FIDStatistics(np.array([3.0, 4.0]), sigma.copy())

        self.assertEqual(stats.frechet_distance(same), 0.0)
        self.assertEqual(stats.frechet_distance(shifted), 25.0)

    def test_different_covariances(self):
        first = FIDStatistics(np.zeros(2), np.diag([1.0, 4.0]))
        second = FIDStatistics(np.zeros(2), np.diag([9.0, 16.0]))

        self.assertAlmostEqual(first.frechet_distance(second), 8.0)


if __name__ == "__main__":
    unittest.main()
