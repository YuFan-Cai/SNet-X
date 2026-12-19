"""Run Gamma-MAP-fixed from the command line. GMAP() retains the historical formula.
"""
from scipy.ndimage import uniform_filter
import numpy as np


Window_size = 5  # A: 5 / B: 9
eps = 1e-7


def GMAP(img, looks):
    size = Window_size
    Cu = 1 / np.sqrt(looks)
    Cmax = np.sqrt(2) * Cu

    img_mean = uniform_filter(img, (size, size))

    img_sqr_mean = uniform_filter(img ** 2, (size, size))
    img_variance = img_sqr_mean - img_mean ** 2

    img_mean = np.where(img_mean == 0, eps, img_mean)
    Ci = np.sqrt(img_variance) / img_mean

    T = Ci ** 2 - Cu ** 2
    T = np.where(T == 0, eps, T)
    afa = (1 + Cu ** 2) / T
    afa = np.where(afa == 0, eps, afa)

    img_output = ((afa - looks - 1) * img_mean + np.sqrt(np.abs(img_mean ** 2 * (afa - looks - 1) ** 2 + 4 * afa * looks * img))) / (2 * afa)
    img_output = np.where(Ci <= Cu, img_mean, img_output)
    img_output = np.where(Ci > Cmax, img, img_output)
    return img_output


if __name__ == '__main__':
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from classical_baselines import main
    main(only='Gamma-MAP-fixed')
