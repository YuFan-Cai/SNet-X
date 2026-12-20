"""Compute M for one aligned, unscaled pair of images.

From the repository root, run both paper tables with
  python reproduce.py --output outputs/published --export-mat
For one image pair, run
  python Judgement-Real/M-index/Evaluation.py --scene CP --filtered outputs/published/predictions/SNet-X_CP.npy

Use Judgement-Real/replicate_real.py for batches and run_M.m for the
MATLAB implementation. NumPy and MATLAB generate different shuffles.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replicate_real import m_index, read as read_band, SCENES


eps = 1e-7
L = 1


def read(file, coordinate=(0, 0)):
    x, y = coordinate
    return read_band(Path(file))[y:, x:]


def ENL(img):
    mean = np.mean(img) ** 2
    Std = np.std(img) ** 2
    if Std == 0:
        Std = eps
    Enl = mean / Std
    return Enl


def EPI(processed, original):
    h, w = processed.shape
    p = 0
    o = 0
    for i in range(h-1):
        for j in range(w-1):
            p += np.abs(processed[i, j] - processed[i+1, j]) + np.abs(processed[i, j] - processed[i, j+1])
            o += np.abs(original[i, j] - original[i+1, j]) + np.abs(original[i, j] - original[i, j+1])
    Epi = np.mean(p / o)
    return Epi


def EPD(processed, original, direction):
    h, w = processed.shape
    processed[processed == 0] = 1
    original[original == 0] = 1
    p = 0
    o = 0
    if direction == 0:
        for i in range(h-1):
            for j in range(w-1):
                p += np.abs(processed[i, j] / processed[i, j+1])
                o += np.abs(original[i, j] / original[i, j+1])
    else:
        for i in range(h - 1):
            for j in range(w - 1):
                p += np.abs(processed[i, j] / processed[i+1, j])
                o += np.abs(original[i, j] / original[i+1, j])
    Epd = np.mean(p / o)
    return Epd


def TCR(processed, original):
    max_p = np.max(processed)
    mul_p = np.mean(processed)
    tcr_p = 20 * np.log10(max_p / mul_p)

    max_o = np.max(original)
    mul_o = np.mean(original)
    tcr_o = 20 * np.log10(max_o / mul_o)
    Tcr = np.abs(tcr_p - tcr_o)
    return Tcr


def Qr(processed, original):
    h, w = processed.shape
    R = np.zeros(shape=(h, w))
    _processed = np.zeros(shape=(h, w))
    for i in range(h):
        for j in range(w):
            if processed[i, j] == 0:
                _processed[i, j] += eps
            else:
                _processed[i, j] = processed[i, j]
            R[i, j] = original[i, j] / _processed[i, j]
            if processed[i, j] == 0 and original[i, j] == 0:
                R[i, j] = 1.0

    Ori = Gaussian_Gamma_filter(original)
    mean_O = Ori.mean()
    _R = Gaussian_Gamma_filter(R)
    mean_R = _R.mean()
    Std_O = np.sqrt(np.sum((Ori - mean_O) ** 2))
    Std_O = np.where(Std_O == 0, eps, Std_O)
    Std_R = np.sqrt(np.sum((_R - mean_R) ** 2))
    Std_R = np.where(Std_R == 0, eps, Std_R)
    Afa = np.sum((Ori - mean_O) * (_R - mean_R)) / (Std_O * Std_R)

    sigma_O = Wavelet(original)
    sigma_R = Wavelet(R)

    Lambda = 0.5
    Q = Lambda * np.abs(sigma_O - sigma_R) + (1 - Lambda) * Afa
    return Q


def Gaussian_Gamma_filter(img):
    from scipy.special import gamma
    Afa = 3   # gamma(Afa) = round(out += i ** (2 - 1) * math.exp(-i) for i in range(20))
    Beta = 1.5
    sigma = 4 / np.pi
    h = round(2 * np.pi * sigma)  # 8
    w = round(gamma(Afa) ** 2 * 2 ** (2 * Afa - 1) * Beta / gamma(2 * Afa - 1))  # 8
    P = 8
    U = np.zeros(shape=(h // 2, w))
    L = np.zeros(shape=(h // 2, w))
    H, W = img.shape
    img = np.pad(img, ((h // 4, h // 4), (w // 2, w // 2)), 'edge')
    temp = np.zeros(shape=(P, H, W))

    for p in range(P):
        Theta = np.pi * p / P
        for y in range(0, h // 2):
            for x in range(-w // 2, w // 2):
                _x = x * np.cos(Theta) - y * np.sin(Theta)
                _y = np.abs(x * np.sin(Theta) + y * np.cos(Theta))
                U[y, x] = _y ** (Afa - 1) * np.exp(-(_x ** 2 / 2 / sigma + _y / Beta)) / (np.sqrt(2) * np.pi * sigma * gamma(Afa) * Beta ** Afa)
        U /= np.sum(np.abs(U))

        for y in range(-h // 2, 0):
            for x in range(-w // 2, w // 2):
                _x = x * np.cos(Theta) - y * np.sin(Theta)
                _y = np.abs(x * np.sin(Theta) + y * np.cos(Theta))
                L[y, x] = _y ** (Afa - 1) * np.exp(-(_x ** 2 / 2 / sigma + _y / Beta)) / (np.sqrt(2) * np.pi * sigma * gamma(Afa) * Beta ** Afa)
        L /= np.sum(np.abs(L))

        for i in range(H):
            for j in range(W):
                u = np.sum(img[i: i + h // 2, j: j + w] * U)
                l = np.sum(img[i: i + h // 2, j: j + w] * L)
                if u == 0:
                    u += eps
                if l == 0:
                    l += eps
                m1 = u / l
                m2 = l / u
                temp[p, i, j] = min(m1, m2)
        temp = np.clip(temp, 0, 1)

    MIN = temp.min(axis=0)
    ESM = 1 - MIN
    return ESM


def Wavelet(img):
    import pywt
    cA, (cH, cV, cD) = pywt.dwt2(img, 'haar')
    sigma = 1 / 0.6745 * np.median(np.abs(cD))
    return sigma


def legacy_metrics(original, filtered):
    # EPD historically replaced zeros in place. Keep the input arrays intact.
    i, f = original.copy(), filtered.copy()
    stats = {"ENL": ENL(f), "TCR": TCR(f, i), "EPI": EPI(f, i),
             "EPD-X": EPD(f, i, 1), "EPD-Y": EPD(f, i, 0)}
    ratio = i/f
    mean, var = ratio.mean(), ratio.var()
    stats["MOR"] = mean
    stats["RI"] = np.log2(abs(mean-1)+2) * np.log2(abs(var-1/L)+2)
    return {key: float(value) if np.isfinite(value) else None for key, value in stats.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--scene", choices=SCENES, help="Use a published noisy scene")
    source.add_argument("--noisy", type=Path, help="Custom noisy TIFF or NPY")
    parser.add_argument("--filtered", type=Path, required=True, help="Filtered TIFF or NPY")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--legacy", action="store_true", help="Include ENL, TCR, EPI, EPD, MOR and RI")
    parser.add_argument("--export-mat", type=Path, help="Save the unchanged I/F pair for run_M.m")
    if len(sys.argv) == 1:
        parser.print_help()
        return
    args = parser.parse_args()
    if args.seed < 0 or args.trials < 1:
        parser.error("Use a nonnegative seed and at least one permutation.")
    source_path = args.noisy
    if args.scene:
        scene, pol = SCENES[args.scene]
        source_path = Path(__file__).resolve().parents[2] / "Data/Test" / scene / f"Test-{pol}.tiff"
    for path in (source_path, args.filtered):
        if not path.is_file():
            parser.error(f"Missing input: {path}")
    noisy, filtered = read(source_path), read(args.filtered)
    if noisy.shape != filtered.shape or min(noisy.shape) <= 25:
        parser.error("Expected matching dimensions larger than 25 pixels per side.")
    result = {"noisy": source_path.name, "filtered": args.filtered.name,
              "zero_count": int((filtered == 0).sum()), "seed": args.seed, "trials": args.trials,
              "metrics": m_index(noisy, filtered, args.seed, args.trials)}
    if args.legacy:
        result["legacy"] = legacy_metrics(noisy, filtered)
    if args.export_mat:
        from scipy.io import savemat
        target = args.export_mat
        if target.suffix.lower() != ".mat" or target.exists():
            parser.error("Choose a new .mat file for the I/F pair.")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            savemat(stream, {"I": noisy, "F": filtered})
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
