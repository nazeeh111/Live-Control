"""Cross-replication and pre-action input audits."""

import unittest
from types import SimpleNamespace

from features import KEYS, WIDTH
from support import as_input, moments, path_counts, ranges


class SupplementaryChecks(unittest.TestCase):
    def test_noise_moments(self):
        self.assertEqual(moments([2] * 4), (4, 4, 0))
        y2, signal, noise = moments([-1, 1, -1, 1])
        self.assertEqual(y2, 0)
        self.assertAlmostEqual(signal, -1 / 3)
        self.assertAlmostEqual(noise, 1 / 3)

    def test_actual_paths_only(self):
        n = len(KEYS)
        limits = ranges([as_input([0] * n), as_input([1] * n)])
        z = WIDTH["history"]
        leaf = [0] * 8
        trees = [[[0, 0.5, 1, 2], leaf, [z, 0.2, 3, 4], leaf, leaf], [[z, 0.0, 1, 2], leaf, leaf]]
        model = SimpleNamespace(trees=trees)
        values = [0] * n
        values[z] = 2
        c = path_counts(as_input(values), limits, model)
        self.assertEqual(c["access_paths"], 1)
        self.assertEqual(c["outside_history"], 0)
        self.assertEqual(c["outside_learner"], 1)
        self.assertEqual(c["out_of_range_paths"], 1)
        values[0] = 0.5 + 1e-11
        self.assertEqual(path_counts(as_input(values), limits, model)["access_paths"], 1)
        values[0] = 0.75
        self.assertEqual(path_counts(as_input(values), limits, model)["access_paths"], 2)
