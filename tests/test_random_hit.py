import math
import unittest
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cgp_align.models.metrics import random_ranking_hit_expectation as chance, sampled_topk_retrieval


class RandomHitTest(unittest.TestCase):
    def test_against_combinations(self):
        for p in range(6):
            for n in range(1, 10):
                for k in range(16):
                    draws = min(k, n + p)
                    expected = 1 - math.comb(n, draws) / math.comb(n + p, draws)
                    self.assertAlmostEqual(chance(p, n, k), expected)

    def test_invalid_and_empty(self):
        self.assertTrue(math.isnan(chance(0, 0, 1)))
        with self.assertRaises(ValueError):
            chance(1.5, 100, 10)

    def test_query_specific_counts(self):
        for requested, expected in [(100, (0.5 + 1)/2), (2, (2/3 + 1)/2)]:
            out = sampled_topk_retrieval(np.eye(3), np.eye(4, 3), np.arange(3),
                                         np.array([0, 1, 1, 1]), n_negatives=requested,
                                         repeats=3, topk=2)
            self.assertEqual(out["n_evaluated"], 2)
            self.assertAlmostEqual(out["random_ranking_expectation"], expected)
