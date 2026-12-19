"""Run NLM-centered from the command line. NLM() retains the historical formula.
"""
import numpy as np


Search = 10
Similarity = 3
eps = 1e-7


def NLM(img):
    h, w = img.shape
    temp = np.zeros(shape=(h, w))
    r = Search
    f = Similarity
    img = np.pad(img, ((r+f, r+f), (r+f, r+f)), 'edge')

    for i in range(h):
        for j in range(w):
            sigma = np.std(img[i: i+2*r+1, j: j+2*r+1])
            Beta = 0.4 * sigma
            if Beta == 0:
                Beta += eps
            C = 0
            Q = 0
            for m in range(2*r+1):
               for n in range(2*r+1):
                   distance = np.mean((img[i+r: i+r+2*f+1, j+r: j+r+2*f+1] - img[i+m: i+m+2*f+1, j+n: j+n+2*f+1]) ** 2)
                   weight = np.exp(-np.max(distance - 2 * sigma ** 2, 0) / Beta ** 2)
                   if m == r and n == r:
                       weight = 1
                   C += weight
                   Q += img[i+m, j+n] * weight
            temp[i, j] = Q / C
    return temp


if __name__ == '__main__':
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from classical_baselines import main
    main(only='NLM-centered')
