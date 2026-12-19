"""The inference tests need NumPy. Core tests remain standard-library only."""

import unittest

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "NumPy is only required for the analysis tests")
class Inference(unittest.TestCase):
    def test_drop_and_restricted_time(self):
        from inference import target, sustained, STEPS

        y = np.array(
            [
                [0.4, 0.8, 0.4, 0.4],
                [0.4, 0.8, 0.4, 0.9],
                [0.2, 0.3, 0.2, 0.2],
                [0.2, 0.3, 0.6, 0.75],
            ]
        )
        self.assertEqual(list(sustained(y)), [True, False, False, False])
        t, miss = target(y, 0.75)
        self.assertEqual(list(t // STEPS), [2, 2, 4, 4])
        self.assertEqual(list(miss), [False, False, True, False])
        self.assertTrue(target(y, 0.75, confirm=True)[1].all())

    def test_tail_mass(self):
        from inference import tail20

        v = np.array([7, 3, 8, 4, 10, 6, 1])
        w = np.array([[1, 1, 1, 1, 1, 1, 1], [0, 2, 2, 0, 1, 0, 2]])
        np.testing.assert_allclose(tail20(v, w), [(1 + 0.4 * 3) / 1.4, 1])

    def test_paired_and_capped(self):
        from inference import resample_metrics, simultaneous

        y = np.random.default_rng(34).normal(size=(4, 16, 3, 10))
        y[:, :, 1] = y[:, :, 0]
        bycell, boot = resample_metrics(y, 512)
        self.assertEqual(bycell.shape, (4, 3, 7))
        np.testing.assert_allclose(boot[:, 0], boot[:, 1])
        a = simultaneous(y[:, :, :, -1], boot[:, :, 0], ["a", "b", "c"], 2.0)
        self.assertNotIn("b", a["eligible"])
        self.assertIsNone(a["bounds"][0]["lower"])
        b = simultaneous(
            y[:, :, :, -1], boot[:, :, 0], ["a", "b", "c"], 2.0, [frozenset(("a", "b"))]
        )
        self.assertIn("b", b["eligible"])

    def test_cluster_means(self):
        from inference import resample_mean, interval

        cells = np.array([[[0.4, 0.3], [0.55, 0.45]], [[0.0, -0.1], [0.9, 0.8]]])
        avg, rep = resample_mean(cells, "triplets", 512)
        np.testing.assert_allclose(rep[:, 0] - rep[:, 1], 0.1)
        self.assertAlmostEqual(float(avg[0]), 0.4625)
        self.assertTrue(interval(0.1, rep[:, 0] - rep[:, 1])["degenerate"])
