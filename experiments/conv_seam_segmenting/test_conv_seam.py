import unittest

import numpy as np

from . import conv_line, regions, seams, truths


class ConvLine(unittest.TestCase):
    def test_admission(self):
        x = np.arange(12.0)
        for y in (0.01 * x**3 - 0.1 * x**2 + x, (x >= 6).astype(float), x.copy()):
            a, c = conv_line.admit(y)
            np.testing.assert_allclose(c.sum(-1), np.diff(y), atol=1e-12)
        a, c = conv_line.admit(0.01 * x**3 - 0.1 * x**2 + x)
        self.assertLess(np.abs(a - c).max(), 1e-12)          # smooth: nothing clipped
        step = (x >= 6).astype(float)
        a, c = conv_line.admit(step)
        deficit = np.abs(a - c).sum(-1)
        self.assertGreater(deficit[4], 0.3)                  # clipped beside the step
        self.assertGreater(deficit[6], 0.3)
        self.assertEqual(deficit[5], 0.0)                    # not in the step's own cell
        mid = conv_line.evaluate(step, c, 0.5)
        self.assertTrue(np.all((mid >= 0.0) & (mid <= 1.0)))  # no overshoot
        cuts = np.zeros(11, dtype=bool)
        cuts[5] = True
        a, c = conv_line.admit(step, cuts)
        self.assertEqual(np.abs(a - c).sum(-1)[[4, 6]].max(), 0.0)   # cut: nothing left to clip

    def test_regions_on_shapes(self):
        rgb, truth = truths.shapes(128)
        labels, _, _ = regions.segment(rgb, 5)
        p, t = labels.ravel().astype(np.int64), truth.ravel().astype(np.int64)
        overlap = np.bincount(p * 5 + t, minlength=(p.max() + 1) * 5).reshape(-1, 5)
        self.assertLess((overlap.sum() - overlap.max(1).sum()) / len(t), 0.01)


if __name__ == "__main__":
    unittest.main()
