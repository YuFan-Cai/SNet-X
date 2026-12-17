"""CPU-only corrected filters and sensitivity checks.

Run all five fixes with --corrected --output runs/classical. The default
seven comparisons stay unchanged. For the original IGARSS Lee result use
paper_baselines.py --methods Lee-legacy. Requires NumPy, SciPy and rasterio or
tifffile. Only Virtual-SAR A/B have corresponding reference images.
"""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
import scipy
from scipy.ndimage import maximum_filter, uniform_filter


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'Data' / 'Test' / 'Virtual-SAR'
REAL = {'CP': 'CP-SAR/Test-RR.tiff', 'ERS': 'ERS-1/Test-VV.tiff',
        'Sentinel': 'Sentinel-1A/Test-VH.tiff'}
CORRECTED = ('Frost-stable', 'Kuan-stable', 'Gamma-MAP-fixed', 'NLM-centered', 'Lee-fixedCV')


def _image(values):
    array = np.asarray(values)
    if (array.ndim != 2 or not array.size or array.dtype.kind not in 'uif'
            or not np.isfinite(array).all() or array.min() < 0):
        raise ValueError('Expected a finite nonnegative linear image, shape H x W')
    return array.astype(np.float64, copy=False)


def _moments(x, size, mode):
    """Population moments, never divide by a zero local mean."""
    if not isinstance(size, (int, np.integer)) or size < 1 or size % 2 == 0:
        raise ValueError('Expected an odd positive window width')
    mean = uniform_filter(x, size, mode=mode)
    second = uniform_filter(x * x, size, mode=mode)
    # Rolling sums may leave a residual after a bright region, even in a
    # completely empty window. An intensity-domain square root would turn
    # a small negative mean into NaN, or a positive residual into a halo.
    np.maximum(mean, 0., out=mean)
    if x.min() == 0:
        empty = maximum_filter(x, size, mode=mode) == 0
        mean[empty] = 0
        second[empty] = 0
    square = mean * mean
    var = second - square
    # E[X^2] - E[X]^2 may have either sign within roundoff of zero.
    var[var <= 32 * np.finfo(np.float64).eps * (second + square)] = 0
    return mean, var


def _cv2(x, size, mode):
    mean, var = _moments(x, size, mode)
    return mean, np.divide(var, mean * mean, out=np.zeros_like(var), where=mean > 0)


def kuan_stable(image, size=5, noise_cv=.25, upper_cv=.37):
    """Keep the release's two thresholds. None disables its upper bypass."""
    if not (np.isfinite(noise_cv) and noise_cv > 0):
        raise ValueError('noise_cv must be positive')
    if upper_cv is not None and not (np.isfinite(upper_cv) and upper_cv > noise_cv):
        raise ValueError('upper_cv must exceed noise_cv or be None')
    x = _image(image)
    mean, ci2 = _cv2(x, size, 'reflect')
    cu2 = noise_cv ** 2
    gain = np.zeros_like(x)
    active = ci2 > cu2
    gain[active] = (1 - cu2 / ci2[active]) / (1 + cu2)
    if upper_cv is not None:
        gain[ci2 >= upper_cv ** 2] = 1
    return mean + gain * (x - mean)


def gamma_map_fixed(image, size=5, looks=1., amplitude=False):
    """Corrected Gamma-MAP. Optionally filter amplitude via its intensity.

    SNAP s1tbx, GammaMap.getGammaMapValue: the discriminant contains
    4 * alpha * looks * mean * center. Divide by alpha before taking the
    root so the transition is well-conditioned near Ci = Cu.
    """
    if not (np.isfinite(looks) and looks > 0):
        raise ValueError('looks must be positive')
    x = _image(image)
    if amplitude:
        x = x * x
    mean, ci2 = _cv2(x, size, 'reflect')
    cu2 = 1 / looks
    transition = (ci2 > cu2) & (ci2 < 2 * cu2)
    out = np.where(ci2 >= 2 * cu2, x, mean)
    reciprocal_alpha = (ci2[transition] - cu2) / (1 + cu2)
    mu = mean[transition]
    b = (1 - (looks + 1) * reciprocal_alpha) * mu
    d = b * b + 4 * reciprocal_alpha * looks * mu * x[transition]
    out[transition] = .5 * (b + np.sqrt(d))
    return np.sqrt(out) if amplitude else out


def frost_stable(image, size=5, damping=3., squared_cv=False):
    """Euclidean distance, edge extension, and normalized exponential weights.

    By default preserve the historical sqrt(damping * CV^2) exponent.
    The optional comparison uses damping * CV^2. A common prefactor
    cancels during normalization and is omitted even at zero variance.
    """
    if not (np.isfinite(damping) and damping >= 0):
        raise ValueError('damping must be finite and nonnegative')
    x = _image(image)
    _, cv2 = _cv2(x, size, 'nearest')
    alpha = damping * cv2
    if not squared_cv:
        np.sqrt(alpha, out=alpha)
    height, width = x.shape
    radius = size // 2
    padded = np.pad(x, radius, mode='edge')
    num, den = np.zeros_like(x), np.zeros_like(x)
    weight = np.empty_like(x)
    for y in range(size):
        for u in range(size):
            distance = np.hypot(y - radius, u - radius)
            np.multiply(alpha, -distance, out=weight)
            np.exp(weight, out=weight)
            den += weight
            weight *= padded[y:y+height, u:u+width]
            num += weight
    return num / den


def nlm_centered(image, search=10, patch=3, bandwidth=.4, stripe=96):
    """Pixelwise NLM with the repository's local sigma and unit self weight.

    search and patch are radii. Apply the IPOL noise correction once per
    patch distance. Each offset needs one box filter per stripe instead
    of one Python patch loop per pixel. Stripes share the same padding.
    """
    if not all(isinstance(k, (int, np.integer)) and k >= 0 for k in (search, patch, stripe)):
        raise ValueError('Expected nonnegative integer radii and integer stripe length')
    if not stripe or not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError('Expected positive stripe length and bandwidth')
    x = _image(image)
    height, width = x.shape
    r, f = search, patch
    _, var = _moments(x, 2 * r + 1, 'nearest')
    data = np.pad(x, r + f, mode='edge')
    out = np.empty_like(x)
    for y in range(0, height, stripe):
        h = min(stripe, height - y)
        ref = data[r+y:r+y+h+2*f, r:r+width+2*f]
        diff = np.empty_like(ref)
        v = var[y:y+h]
        correction = 2 * v
        inv = np.divide(-1., bandwidth ** 2 * v, out=np.zeros_like(v), where=v > 0)
        # The central candidate contributes its pixel with weight one.
        num = x[y:y+h].copy()
        den = np.ones_like(num)
        for j in range(2 * r + 1):
            for i in range(2 * r + 1):
                if j == r and i == r:
                    continue
                alt = data[y+j:y+j+h+2*f, i:i+width+2*f]
                np.subtract(alt, ref, out=diff)
                np.square(diff, out=diff)
                uniform_filter(diff, 2 * f + 1, output=diff)
                weight = diff[f:f+h, f:f+width]
                weight -= correction
                np.maximum(weight, 0., out=weight)
                weight *= inv
                np.exp(weight, out=weight)
                den += weight
                weight *= alt[f:f+h, f:f+width]
                num += weight
        np.divide(num, den, out=out[y:y+h])
        np.copyto(out[y:y+h], x[y:y+h], where=v == 0)
    return out


def _load(name, file):
    # Running Lee/Lee.py directly can shadow the Lee package.
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def methods(variant, include_lee=False):
    size = 5 if variant == 'A' else 9
    options = {
        'Frost-stable': (frost_stable, dict(size=size, damping=3., squared_cv=False)),
        'Frost-CV2': (frost_stable, dict(size=size, damping=3., squared_cv=True)),
        'Kuan-stable': (kuan_stable, dict(size=size, noise_cv=.25, upper_cv=.37)),
        'Kuan-noUpper': (kuan_stable, dict(size=size, noise_cv=.25, upper_cv=None)),
        'Gamma-MAP-fixed': (gamma_map_fixed, dict(size=size, looks=1., amplitude=False)),
        'Gamma-MAP-intensity': (gamma_map_fixed, dict(size=size, looks=1., amplitude=True)),
        'NLM-centered': (nlm_centered, dict(search=10, patch=3, bandwidth=.4, stripe=96)),
    }
    if include_lee:
        options['Lee-fixedCV'] = (_load('lee_filter', 'Lee/Lee.py').Lee,
                                  dict(size=size, noise_cv=.5227))
    return options


def read(path):
    try:
        from tifffile import imread
    except ImportError:
        import rasterio
        with rasterio.open(path) as src:
            if src.count != 1:
                raise ValueError(f'Expected a single band in {path}')
            return src.read(1)
    return imread(path)


def main(only=None):
    parser = argparse.ArgumentParser(description=f'Run {only} only.' if only else __doc__)
    parser.add_argument('--output', required=only is None, type=Path,
                        default=Path('outputs/classical'), help='New results, never overwrite')
    parser.add_argument('--variants', nargs='+', choices=['A', 'B', *REAL], default=['A', 'B'])
    if only:
        parser.set_defaults(methods=[only])
    else:
        select = parser.add_mutually_exclusive_group()
        select.add_argument('--methods', nargs='+', choices=[*methods('A'), 'Lee-fixedCV'],
                            default=list(methods('A')))
        select.add_argument('--corrected', dest='methods', action='store_const', const=CORRECTED,
                            help='Run the five corrected methods, including Lee-fixedCV')
    args = parser.parse_args()
    if len(set(args.variants)) != len(args.variants) or len(set(args.methods)) != len(args.methods):
        parser.error('Duplicate variants or methods')
    args.output.mkdir(parents=True, exist_ok=True)
    for variant in args.variants:
        for name in args.methods:
            stem = args.output / f'{name}_{variant}'
            if any(stem.with_suffix(suf).exists() for suf in ['.json', '.npy']):
                parser.error(f'Output exists for {stem}, choose a fresh folder')
    metrics = _load('metrics', 'SNet-X/virtual_metrics.py')
    for variant in args.variants:
        if variant in REAL:
            test, ref = DATA.parent / REAL[variant], None
        else:
            test, ref = (DATA / f'{kind}-{variant}.tiff' for kind in ('Test', 'Refer'))
        image = _image(read(test))
        reference = read(ref) if ref else None
        options = methods('A' if variant in ('A', 'Sentinel') else 'B',
                          include_lee='Lee-fixedCV' in args.methods)
        for name in args.methods:
            target = args.output / f'{name}_{variant}.npy'
            func, config = options[name]
            start = time.perf_counter()
            result = func(image, **config)
            elapsed = time.perf_counter() - start
            if result.shape != image.shape or not np.isfinite(result).all() or result.min() < 0:
                raise ValueError(f'Invalid output for {target.name}')
            values = metrics.score(result, reference) if ref else None
            np.save(target, result, allow_pickle=False)
            record = dict(method=name, parameters=config, variant=variant, device='cpu',
                          shape=list(image.shape), dtype=str(result.dtype), seconds=elapsed,
                          numpy=np.__version__, scipy=scipy.__version__, scores=values,
                          peak=255. if ref else None, cv=.5227 if ref else None, window='full',
                          sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in (test, ref, target) if p})
            target.with_suffix('.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
            print(target.name, f'{elapsed:.3f}s', values, flush=True)


if __name__ == '__main__':
    main()
