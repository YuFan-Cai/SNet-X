"""Multiplicative Lee filter for nonnegative single-band SAR amplitude.

Use Lee(image, size=9, noise_cv=0.5227) or run this file with --help.
"""
from scipy.ndimage import maximum_filter, uniform_filter
import numpy as np


Window_size = 9  # A: 5 / B: 9


def Lee(img, size=None, noise_cv=0.5227):
    """Return a float64 estimate using a separately specified speckle CV.

    The default CV assumes single-look amplitude. Supply the appropriate
    noise CV for other units or looks. Estimating it in the same window
    as the signal variance cancels the adaptive gain.
    """
    size = Window_size if size is None else size
    if not isinstance(size, (int, np.integer)) or size <= 0 or size % 2 == 0:
        raise ValueError('Expected a positive odd window width')
    if not np.isscalar(noise_cv) or not np.isfinite(noise_cv) or noise_cv <= 0:
        raise ValueError('noise_cv must be finite and positive')
    x = np.asarray(img)
    if (x.ndim != 2 or not x.size or x.dtype.kind not in 'uif'
            or not np.isfinite(x).all() or x.min() < 0):
        raise ValueError('Expected a finite nonnegative 2-D image')
    x = x.astype(np.float64, copy=False)
    mean = uniform_filter(x, (size, size))
    # Rolling sums may leave a tiny residual in an all-zero footprint.
    if x.min() == 0:
        np.maximum(mean, 0., out=mean)
        mean[maximum_filter(x, size) == 0] = 0
    local_var = uniform_filter(x ** 2, (size, size)) - mean ** 2
    noise_var = mean ** 2 * noise_cv ** 2
    signal_var = np.maximum((local_var - noise_var) / (1 + noise_cv ** 2), 0)
    total = noise_var + signal_var
    gain = np.divide(signal_var, total, out=np.zeros_like(total), where=total > 0)
    return mean + gain * (x - mean)


if __name__ == '__main__':
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from classical_baselines import main
    main(only='Lee')
