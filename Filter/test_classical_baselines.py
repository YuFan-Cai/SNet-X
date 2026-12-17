"""Small independent references. Run with python -B Filter/test_classical_baselines.py -v."""
import importlib.util
import json
import math
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import classical_baselines as cb


def original(relative):
    spec = importlib.util.spec_from_file_location('historical', cb.HERE / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def local_reference(x, kind, size, looks=1):
    n = size // 2
    a = np.pad(x.astype(float), n, mode='edge' if kind == 'frost' else 'symmetric')
    y = np.zeros_like(x, dtype=float)
    for row, col in np.ndindex(x.shape):
        box = a[row:row+size, col:col+size]
        mu, s = box.mean(), box.std()
        center = x[row, col]
        ci = s / mu if mu else 0
        if kind == 'frost':
            weights = np.array([[math.exp(-math.sqrt(3)*ci*math.hypot(j-n, i-n))
                                 for i in range(size)] for j in range(size)])
            result = (weights*box).sum() / weights.sum()
        elif kind == 'kuan':
            weight = 0 if ci <= .25 else 1 if ci >= .37 else (1-(.25/ci)**2)/(1+.25**2)
            result = center*weight + mu*(1-weight)
        elif kind == 'gamma':
            cu = 1 / math.sqrt(looks)
            if ci <= cu:
                result = mu
            elif ci >= math.sqrt(2)*cu:
                result = center
            else:
                alpha = (1+cu**2)/(ci**2-cu**2)
                b = alpha-looks-1
                result = (b*mu + math.sqrt((b*mu)**2 + 4*alpha*looks*mu*center))/(2*alpha)
        else:
            raise ValueError(kind)
        y[row, col] = result
    return y


def nlm_reference(image, r, f):
    source = np.pad(image.astype(float), r + f, mode='edge')
    out = np.zeros_like(image, dtype=float)
    for row, col in np.ndindex(out.shape):
        y, x = row+r+f, col+r+f
        ref = source[y-f:y+f+1, x-f:x+f+1]
        sigma = source[y-r:y+r+1, x-r:x+r+1].std()
        if sigma == 0:
            out[row, col] = image[row, col]
            continue
        c, q = 0., 0.
        for j in range(y-r, y+r+1):
            for i in range(x-r, x+r+1):
                patch = source[j-f:j+f+1, i-f:i+f+1]
                d = ((ref - patch)**2).mean()
                w = math.exp(-max(d-2*sigma**2, 0.)/(.4*sigma)**2)
                c += w
                q += w * source[j, i]
        out[row, col] = q/c
    return out


class ClassicalTest(unittest.TestCase):
    x = np.random.default_rng(42).integers(0, 32, (7, 11), dtype=np.uint8)

    def test_standalone_scripts_dispatch_to_corrected_methods(self):
        entries = {'Frost/Frost.py': 'Frost-stable', 'Gamma-MAP/GMAP.py': 'Gamma-MAP-fixed',
                   'Kuan/Kuan.py': 'Kuan-stable', 'Lee/Lee.py': 'Lee-fixedCV',
                   'NLM/NLM.py': 'NLM-centered'}
        self.assertEqual(set(entries.values()), set(cb.CORRECTED))
        for file, method in entries.items():
            with self.subTest(file=file), patch.object(sys, 'path', sys.path.copy()), \
                    patch.object(cb, 'main') as main:
                runpy.run_path(str(cb.HERE / file), run_name='__main__')
                main.assert_called_once_with(only=method)

    def test_corrected_cli_and_paper_lee_are_distinct(self):
        self.assertEqual(len(cb.methods('A')), 7)
        self.assertNotIn('Lee-fixedCV', cb.methods('A'))
        image = np.linspace(1., 2., 12 * 15).reshape(12, 15)
        image[4, 6] = 30
        with tempfile.TemporaryDirectory() as tmp, patch.object(cb, 'read', return_value=image), \
                patch.object(cb, 'DATA', Path(tmp)), \
                patch.object(sys, 'argv', ['classical_baselines.py', '--variants', 'A',
                                          '--corrected', '--output', tmp]):
            for kind in ('Test', 'Refer'):
                (Path(tmp) / f'{kind}-A.tiff').touch()
            cb.main()
            self.assertEqual({p.stem for p in Path(tmp).glob('*.npy')},
                             {name + '_A' for name in cb.CORRECTED})
            lee = original('Lee/Lee.py')
            fixed = np.load(Path(tmp)/'Lee-fixedCV_A.npy')
            np.testing.assert_allclose(fixed, lee.lee_fixed_cv(image, 5, .5227))
            np.testing.assert_array_equal(fixed, lee.Lee(image, 5))
            from paper_baselines import run_python
            legacy, cfg = run_python('Lee-legacy', 'A', image, 0, 1, .5227)
            self.assertTrue(cfg['historical'])
            np.testing.assert_allclose(legacy, cb.uniform_filter(image, 5), atol=1e-12)
            self.assertFalse(np.allclose(fixed, legacy))
            default, cfg = run_python('Lee', 'A', image, 0, 1, .5227)
            self.assertFalse(cfg['historical'])
            np.testing.assert_array_equal(fixed, default)
            meta = json.loads((Path(tmp)/'Lee-fixedCV_A.json').read_text(encoding='utf-8'))
            self.assertEqual(meta['parameters']['noise_cv'], .5227)

    def test_lee_gain_and_units(self):
        lee = original('Lee/Lee.py').Lee
        image = np.full((5, 5), 2, dtype=np.uint16)
        image[2, 2] = 32
        mu, var = image.mean(), image.var()
        cv = .5227
        signal = (var - mu**2 * cv**2) / (1 + cv**2)
        expected = mu + signal / (signal + mu**2 * cv**2) * (32 - mu)
        self.assertAlmostEqual(lee(image, 5)[2, 2], expected)
        self.assertGreater(expected, mu)
        self.assertLess(lee(image, 5, 1.)[2, 2], expected)
        np.testing.assert_allclose(lee(image*2., 5), 2.*lee(image, 5))
        for x in (np.zeros((4, 4)), np.full((6, 3), 5.)):
            np.testing.assert_allclose(lee(x), x)
        for x, size, c in [(image, 4, cv), (image, 3, 0), (-image.astype(float), 3, cv),
                           (image*np.nan, 3, cv)]:
            with self.assertRaises(ValueError):
                lee(x, size, c)

    def test_constant_and_zero(self):
        with np.errstate(invalid='raise', divide='raise', over='raise'):
            for val in [0., .1, 9., 1e5]:
                for shape in [(1, 1), (4, 9), (8, 1)]:
                    x = np.full(shape, val)
                    for name, (func, params) in cb.methods('B').items():
                        with self.subTest(method=name, shape=shape, value=val):
                            out = func(x, **params)
                            np.testing.assert_allclose(out, x, rtol=1e-12, atol=0)

    def test_references(self):
        x = self.x.copy()
        x[:3, :4] = 0
        for name, func in [('frost', cb.frost_stable), ('kuan', cb.kuan_stable)]:
            for size in (3, 9):
                np.testing.assert_allclose(func(x, size), local_reference(x, name, size), atol=1e-11)
        for looks in (1, 3, 4.3):
            np.testing.assert_allclose(cb.gamma_map_fixed(x, 3, looks),
                                       local_reference(x, 'gamma', 3, looks), atol=1e-11)

    def test_zero_neighborhood_after_bright_region(self):
        x = np.zeros((10, 80))
        x[:, :20] = np.random.default_rng(91).uniform(1, 250, (10, 20))
        with np.errstate(invalid='raise', divide='raise'):
            for name, (func, params) in cb.methods('A', include_lee=True).items():
                with self.subTest(method=name):
                    out = func(x, **params)
                    self.assertTrue(np.isfinite(out).all() and out.min() >= 0)
                    np.testing.assert_array_equal(out[:, 50:], 0)

    def test_nlm_pixel_reference_stripes_and_alignment(self):
        for r, f in [(0, 3), (2, 0), (2, 1), (3, 2)]:
            expected = nlm_reference(self.x, r, f)
            np.testing.assert_allclose(cb.nlm_centered(self.x, r, f, stripe=3), expected, atol=1e-11)
            np.testing.assert_allclose(cb.nlm_centered(self.x, r, f, stripe=100), expected, atol=1e-11)
        np.testing.assert_array_equal(cb.nlm_centered(self.x, 0, 2), self.x)
        legacy = original('NLM/NLM.py')
        legacy.Search, legacy.Similarity = 0, 2
        self.assertFalse(np.array_equal(legacy.NLM(self.x.astype(float)), self.x))

    def test_scale_and_transition(self):
        x = np.array([[0., 0., 0.], [0., 4., 0.], [4., 4., 4.]])
        expected = local_reference(x, 'gamma', 3)
        np.testing.assert_allclose(cb.gamma_map_fixed(x, 3), expected, atol=1e-11)
        np.testing.assert_allclose(cb.gamma_map_fixed(7*x, 3), expected*7, atol=1e-11)
        legacy = original('Gamma-MAP/GMAP.py')
        legacy.Window_size = 3
        self.assertGreater(abs(legacy.GMAP(x*7, 1)[1, 1] - 7*legacy.GMAP(x, 1)[1, 1]), .1)
        for name, (func, params) in cb.methods('A').items():
            with self.subTest(method=name):
                np.testing.assert_allclose(func(self.x*2.5, **params),
                                           func(self.x, **params)*2.5, atol=1e-10)

    def test_unchanged_regular_inputs(self):
        x = self.x.astype(float) + 1.
        frost = original('Frost/Frost.py')
        kuan = original('Kuan/Kuan.py')
        np.testing.assert_allclose(cb.frost_stable(x, 9), frost.Frost(x), atol=1e-11)
        np.testing.assert_allclose(cb.kuan_stable(x, 9), kuan.Kuan(x), atol=1e-11)
        with np.errstate(invalid='ignore'):
            self.assertTrue(np.isnan(frost.Frost(np.ones((3, 4)))).all())

    def test_validation(self):
        for bad in ([-1], [[-1.]], [[np.nan]], [[np.inf]], np.zeros((1, 2, 3))):
            with self.assertRaises(ValueError):
                cb.kuan_stable(bad)
        with self.assertRaises(ValueError):
            cb.gamma_map_fixed(self.x, looks=0)
        with self.assertRaises(ValueError):
            cb.frost_stable(self.x, size=4)
        with self.assertRaises(ValueError):
            cb.nlm_centered(self.x, stripe=0)


if __name__ == '__main__':
    unittest.main()
