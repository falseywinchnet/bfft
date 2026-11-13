import unittest

import numpy as np

from ..conv_seam_segmenting import truths
from . import v4


class V4(unittest.TestCase):
    def test_tree_and_readout(self):
        rgb, truth = truths.shapes(96)
        tree = v4.build(rgb)
        pixels = rgb.shape[0] * rgb.shape[1]
        self.assertEqual(len(tree["left"]), pixels - 1)             # a full binary tree over the pixels
        self.assertAlmostEqual(tree["population"][-1], pixels)       # the root holds every pixel
        exact = v4.at_price(tree, 0.0)
        self.assertGreater(exact["psnr"], 60.0)                      # free numbers: the image itself
        coarse, fine = v4.at_price(tree, 1e-2), v4.at_price(tree, 1e-4)
        self.assertLess(coarse["numbers"], fine["numbers"])
        self.assertLess(coarse["psnr"], fine["psnr"])
        labels = v4.at_count(tree, 5)
        self.assertEqual(len(np.unique(labels)), 5)
        p, t = labels.ravel().astype(np.int64), truth.ravel().astype(np.int64)
        overlap = np.bincount(p * 5 + t, minlength=25).reshape(5, 5)
        self.assertLess((overlap.sum() - overlap.max(1).sum()) / len(t), 0.02)

    def test_sums_add(self):
        rgb, _ = truths.shapes(48, noise=0.02)
        tree = v4.build(rgb)
        # the root's plane fit from added sums equals a direct least-squares fit
        phi = v4._monomials(48, 48)[:, :3]
        direct, *_ = np.linalg.lstsq(phi, tree["lab"].reshape(-1, 3), rcond=None)
        np.testing.assert_allclose(tree["coefficients"][1][-1, :3], direct, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
