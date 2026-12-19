"""Run Kuan-stable from the command line. Kuan() retains the historical formula.
"""
from scipy.ndimage import uniform_filter
import numpy as np


Window_size = 9  # A: 5 / B: 9
Cu = 0.25
Cmax = 0.37
eps = 1e-7


def Kuan(img):
    size = Window_size

    img_mean = uniform_filter(img, (size, size))

    img_sqr_mean = uniform_filter(img ** 2, (size, size))
    img_variance = img_sqr_mean - img_mean ** 2

    img_mean = np.where(img_mean == 0, eps, img_mean)
    Ci = np.sqrt(img_variance) / img_mean

    T = 1 + Cu ** 2
    Ci = np.where(Ci == 0, eps, Ci)
    img_weights = (1 - Cu ** 2 / Ci ** 2) / T
    img_weights = np.where(Ci <= Cu, 0.0, img_weights)
    img_weights = np.where(Ci >= Cmax, 1.0, img_weights)

    img_output = img_mean + img_weights * (img - img_mean)
    return img_output


if __name__ == '__main__':
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from classical_baselines import main
    main(only='Kuan-stable')
