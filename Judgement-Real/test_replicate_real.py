"""Small CPU-only tests for the MATLAB M-index port."""
from itertools import permutations
import unittest

import numpy as np

from replicate_real import block_stats, homogeneity, m_index


class TestMeasure(unittest.TestCase):
    def test_block_edges_and_std(self):
        x = np.arange(1., 10*12+1).reshape(10, 12)
        mean, enl = block_stats(x, size=3)
        # As in the MATLAB callback, even a complete last column is removed.
        self.assertEqual(mean.shape, (3, 3))
        for i, j in np.ndindex(mean.shape):
            b = x[i*3:i*3+3, j*3:j*3+3]
            self.assertEqual(mean[i, j], b.mean())
            self.assertAlmostEqual(enl[i, j], .2732*b.mean()**2/b.var(ddof=1))

    def test_glcm(self):
        q = np.array([[0, 3, 31], [1, 21, 4]], dtype=np.int8)
        values = []
        for i, j in np.ndindex(q.shape):
            for di, dj in ((0, 1), (-1, 1), (-1, 0), (-1, -1)):
                if 0 <= i+di < q.shape[0] and 0 <= j+dj < q.shape[1]:
                    diff = int(q[i, j])-int(q[i+di, j+dj])
                    values.append(1/(1+diff**2))
        self.assertAlmostEqual(homogeneity(q, 1), np.mean(values))
        expected = np.mean([1/(1+(float(x)-float(y))**2) for x, y in permutations(q.flat, 2)])
        shuffled = [homogeneity(np.reshape(p, q.shape), 1) for p in permutations(q.flat)]
        self.assertAlmostEqual(np.mean(shuffled), expected)

    def test_identity_and_reproducibility(self):
        x = np.random.default_rng(5).rayleigh(size=(100, 100))
        self.assertEqual(m_index(x, x)["status"], "infinite_or_undefined")
        y = 0.5 + x*0.1
        a = m_index(x, y)
        self.assertEqual(a, m_index(x, y))
        self.assertEqual(a["status"], "ok")
        self.assertEqual(len(a["H_shuffles"]), 10)
        self.assertEqual(a["M_at_expected_H"], m_index(x, y, seed=7)["M_at_expected_H"])
        self.assertNotEqual(a["M"], m_index(x, y, seed=7)["M"])


if __name__ == "__main__":
    unittest.main()
