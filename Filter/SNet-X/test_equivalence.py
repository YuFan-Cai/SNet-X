"""Deterministic CPU regression tests. Run python Filter/SNet-X/test_equivalence.py."""
import unittest

import torch
import torch.nn.functional as F

import Net
from inference import HERE, load_model, predict


def reference(x, layer, size, dilation, use_mean):
    """Legacy patch computation, independent of the optimized kernel and padding."""
    n, channels, h, w = x.shape
    radius = (size // 2) * dilation
    padded = F.pad(x, (radius,) * 4, mode="replicate")
    patches = F.unfold(padded, size, dilation=dilation)
    patches = patches.reshape(n, channels, size * size, h * w).transpose(2, 3)
    anchor = patches.mean(-1) if use_mean else patches[..., size * size // 2]
    residuals = patches - anchor.unsqueeze(-1)
    detail = torch.einsum("bcnk,ckd->bcnd", residuals, layer.weight).sum(1)
    result = detail + F.linear(anchor.transpose(1, 2), layer.linear.weight)
    return result.transpose(1, 2).reshape(n, -1, h, w)


class ConvXTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.random.default_generator.manual_seed(42)

    def test_forward_and_gradients(self):
        for cls in (Net.CONV_A, Net.CONV_B):
            for size, dilation in ((3, 1), (3, 2), (3, 3), (5, 2)):
                with self.subTest(layer=cls.__name__, size=size, dilation=dilation):
                    layer = cls(3, 5, size, dilation).double()
                    x = torch.randn(2, 3, 11, 13, dtype=torch.float64, requires_grad=True)
                    expected = reference(x, layer, size, dilation, cls is Net.CONV_A)
                    actual = layer(x)
                    torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-11)
                    cotangent = torch.randn_like(expected)
                    variables = x, layer.weight, layer.linear.weight
                    legacy = torch.autograd.grad(expected, variables, cotangent)
                    fast = torch.autograd.grad(actual, variables, cotangent)
                    for name, a, b in zip(("input", "weight", "linear"), fast, legacy):
                        with self.subTest(gradient=name):
                            torch.testing.assert_close(a, b, rtol=1e-11, atol=1e-11)

    @torch.inference_mode()
    def test_released_checkpoints(self):
        # The final 32-pixel tiles cover only 3 rows and 9 columns. The two
        # interior seams cross high-contrast steps in different directions.
        image = torch.rand(67, 73)
        image[32:, :] += 1
        image[:, 64:] += 2
        for variant in ("A", "B"):
            with self.subTest(checkpoint=variant):
                path = HERE / "Weight" / f"model_{variant}.pth"
                mixer = Net.Mixer().eval()
                mixer.load_state_dict(torch.load(path, map_location="cpu", weights_only=True),
                                      strict=True)
                expected = mixer(image[None], key=False)[0]
                self.assertGreater(expected.max().item(), 0)
                fused = load_model(path, "cpu")
                self.assertEqual(fused.halo, 29)
                torch.testing.assert_close(fused(image[None])[0], expected)
                for step in (0, 32):
                    torch.testing.assert_close(predict(fused, image, step), expected.clamp_min(0),
                                               rtol=5e-5, atol=5e-5)

                # Check all 17 layers against the original arithmetic on a tiny
                # crop. Both data variants use model_A in the key=False path.
                mixer.double()
                crop = image[29:36, 59:68].double()[None]
                result = crop[:, None]
                dilations = [1] * 4 + [2] * 3 + [3] * 3 + [2] * 3 + [1] * 4
                self.assertEqual(len(mixer.model_A.net), len(dilations))
                for index, (block, rate) in enumerate(zip(mixer.model_A.net, dilations)):
                    result = reference(result, block.kernel, 3, rate, use_mean=True)
                    if index + 1 < len(dilations):
                        result = result.relu()
                torch.testing.assert_close(mixer(crop, key=False), result[:, 0],
                                           rtol=1e-10, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
