"""Small CPU regression tests for the additional released checkpoints."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

import neural_baselines as nb


class NeuralBaselines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.scene = nb.read_image(nb.CASES["A"][1])[:104, :116]

    def test_tiled_matches_whole_rectangular(self):
        for method in nb.METHODS:
            with self.subTest(method=method):
                net = nb.load_model(method, "A", "cpu")
                whole = nb.predict(method, net, self.scene, tile_size=0)
                tiled = nb.predict(method, net, self.scene, tile_size=52)
                self.assertEqual(tiled.shape, self.scene.shape)
                self.assertTrue(np.isfinite(tiled).all())
                err = np.linalg.norm(tiled-whole)/np.linalg.norm(whole)
                self.assertLess(err, 1.e-5, (method, err))

    def test_missing_weight_does_not_fall_back(self):
        with patch.object(nb, "checkpoint", return_value=Path("missing.pth")):
            with self.assertRaises(FileNotFoundError):
                nb.load_model("ID-CNN", "B", "cpu")

    def test_incomplete_state_rejected(self):
        with patch.object(torch, "load", return_value={}):
            with self.assertRaises(RuntimeError):
                nb.load_model("ID-CNN", "A", "cpu")

    def test_normalization_is_global_and_handles_constants(self):
        for method in nb.NORMALIZED:
            with self.subTest(method=method):
                net = nb.load_model(method, "A", "cpu")
                constant = np.full((8, 8), 77.)
                np.testing.assert_array_equal(nb.predict(method, net, constant), constant)

    def test_pooling_grid_and_nonfinite(self):
        net = nb.load_model("Noise2Noise", "A", "cpu")
        with self.assertRaises(ValueError):
            nb.predict("Noise2Noise", net, self.scene, tile_size=11)
        with self.assertRaises(ValueError):
            nb.predict("Noise2Noise", net, np.full((8, 8), np.nan))


if __name__ == "__main__":
    unittest.main()
