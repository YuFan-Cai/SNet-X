"""CPU regression checks for training, preprocessing and paper metrics."""
import sys
import unittest
from hashlib import sha256

import numpy as np
import torch

import Net
from train import objective, rotated_patch, read_band, ROOT
from virtual_metrics import score, TABLE2
from experiment import crops, plan
from build_pairs import FIXTURE, make_b, grayscale
from inference import load_model, predict

sys.path.insert(0, str(ROOT))
from Adjustment import center2


class PaperChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.random.default_generator.manual_seed(42)

    def test_joint_objective_and_branch_gradients(self):
        model = Net.Mixer()
        x = torch.rand(2, 12, 13)
        y = torch.rand_like(x)
        a, b = model(x, key=True)
        total, fit, match = objective(model, x, y, joint=True)
        torch.testing.assert_close(fit, (a-y).square().mean())
        torch.testing.assert_close(match, (a-b).square().mean())
        torch.testing.assert_close(total, fit+match)
        aux = model.model_B.net[-1].kernel.linear.weight
        grad, = torch.autograd.grad(total, aux, retain_graph=True)
        direct, = torch.autograd.grad((a.detach()-b).square().mean(), aux)
        torch.testing.assert_close(grad, direct)
        total.backward()
        for branch in (model.model_A, model.model_B):
            norm = torch.stack([p.grad.norm() for p in branch.parameters()]).norm()
            self.assertTrue(torch.isfinite(norm) and norm > 0)
        for block in model.model_B.net:
            self.assertEqual(torch.count_nonzero(block.kernel.weight.grad[:, 4, :]), 0)
        model.zero_grad(set_to_none=True)
        single, reg, agree = objective(model, x, y)
        torch.testing.assert_close(single, fit)
        self.assertEqual(agree.item(), 0)
        single.backward()
        self.assertTrue(all(p.grad is None for p in model.model_B.parameters()))

    def test_sample_plan_and_rotations(self):
        params, token = plan(31500, 42, 1, "cpu")
        self.assertEqual(plan(31500, 42, 1, "cpu")[1], token)
        self.assertNotEqual(plan(31500, 42, 2, "cpu")[1], token)
        self.assertTrue(torch.equal(params[:, 0].sort().values, torch.arange(31500)))
        data = torch.randint(256, size=(3,2,256,256), dtype=torch.uint8)
        p = torch.tensor([[a%3, y, x, a] for a in range(4)
                          for y, x in ((0,0), (0,224), (224,0), (224,224), (17,71))])
        actual = crops(data, p)
        for sample, (idx, y, x, a) in zip(actual, p.tolist()):
            expected = rotated_patch(data[idx].numpy(), y, x, a*90)
            np.testing.assert_array_equal(sample.numpy(), np.stack(expected))

    def test_training_and_test_geometry(self):
        src = ROOT/"Data/Train"
        a = [(src/name/"00156.jpg").read_bytes() for name in ("Noisy_A","Clean_A")]
        for k, v in zip(FIXTURE, (*a, *make_b(*map(grayscale, a)))):
            self.assertEqual(sha256(v).hexdigest(), FIXTURE[k])
        base = ROOT/"Data/Test/Virtual-SAR"
        for name in ("Test", "Refer"):
            orig, result = (read_band(base/f"{name}-{v}.tiff") for v in "AB")
            np.testing.assert_array_equal(center2(orig.astype(float), name=="Test"), result)

    def test_metrics_guards(self):
        x = np.ones((18, 26))
        self.assertEqual(score(x, x), {"ssim": 1., "psnr": "Infinity", "delta_enl": 0.})
        with self.assertRaises(ValueError):
            score(x, x[:, :13])
        with self.assertRaises(ValueError):
            score(x, x*np.nan)
        with self.assertRaises(ValueError):
            score(x[:, :10], x[:, :10])

    def test_full_scene_reference(self):
        base = ROOT/"Data/Test/Virtual-SAR"
        for v, target, noisy in (("A", TABLE2["SNet-X"], TABLE2["Noisy"]),
                                 ("B", (.5275,24.9050,.6391), (1.1648,16.1771,.1902))):
            x, y = [read_band(base/f"{name}-{v}.tiff") for name in ("Test", "Refer")]
            self.assertEqual(x.shape, (1024,1024))
            self.assertEqual(tuple(round(z,4) for z in score(x,y).values()), noisy)
            net = load_model(ROOT/f"Filter/SNet-X/Weight/model_{v}.pth")
            out = predict(net, torch.as_tensor(x, dtype=torch.float32), tile_size=256).numpy()
            self.assertEqual(tuple(round(z,4) for z in score(out,y).values()), target)


if __name__ == "__main__":
    unittest.main()
