"""Re-evaluate the released Virtual-SAR images. Table 2 uses the entire A scene."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import correlate1d

ROOT = Path(__file__).resolve().parents[2]

TABLE2 = {"Noisy": (1.2681, 15.4647, .2234), "Lee-legacy": (.6264, 24.2969, .5588),
          "POAC": (.3373, 20.8905, .4450), "MuLoG-BM3D": (.9553, 23.7250, .5065),
          "deSpeckNet": (.2151, 25.7529, .6617), "SNet-X": (.1465, 25.7875, .6706)}
WINDOW = np.exp(-.5 * (np.arange(-5, 6) / 1.5)**2)
WINDOW /= WINDOW.sum()


def gaussian(x):
    return correlate1d(correlate1d(x, WINDOW, axis=1), WINDOW, axis=0)[5:-5, 5:-5]


def enl(x):
    v = x.var()
    return x.mean()**2 / (v if v else 1e-12)


def score(image, reference, peak=255., cv=.5227):
    x, y = (np.asarray(a, np.float64) for a in (image, reference))
    if x.shape != y.shape or x.ndim != 2 or min(x.shape) < 11:
        raise ValueError(f"Need two aligned single bands of at least 11x11: {x.shape}, {y.shape}")
    if not (np.isfinite(x).all() and np.isfinite(y).all() and peak > 0 and cv > 0):
        raise ValueError("Check finite inputs and positive peak and Cv.")
    mx, my = gaussian(x), gaussian(y)
    c1, c2 = (.01*peak)**2, (.03*peak)**2
    a = (2*mx*my+c1)/(mx*mx+my*my+c1)
    b = (2*(gaussian(x*y)-mx*my)+c2)/(gaussian(x*x)-mx*mx+gaussian(y*y)-my*my+c2)
    mse = np.square(x-y).mean()
    return {"delta_enl": float(cv**2*abs(enl(x)-enl(y))),
            "psnr": float(10*np.log10(peak**2/mse)) if mse else "Infinity",
            "ssim": float((a*b).mean())}


def evaluate(variant, predictions, window="full", cv=.5227, extra=False,
             folder=ROOT / "Data/Test/Virtual-SAR"):
    def load(p):
        if p.suffix.lower() == ".npy":
            a = np.load(p, allow_pickle=False)
        else:
            try:
                import tifffile
            except ImportError:
                try:
                    import rasterio
                except ImportError:
                    import cv2
                    a = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
                    if a is None:
                        raise ValueError(f"Could not read {p}")
                else:
                    with rasterio.open(p) as ds:
                        if ds.count != 1:
                            raise ValueError(f"Expected one band in {p}")
                        a = ds.read(1)
            else:
                a = tifffile.imread(p)
        if a.ndim != 2 or a.dtype.kind not in "uif":
            raise ValueError(f"Expected a real-valued band in {p}")
        return np.asarray(a, np.float64)
    test, ref = [folder / f"{name}-{variant}.tiff" for name in ("Test", "Refer")]
    raw, reference = load(test), load(ref)
    if raw.shape != reference.shape:
        raise ValueError("Test/reference mismatch")
    if window == "ul256":
        raw, reference = raw[:256, :256], reference[:256, :256]
    result = dict(variant=variant, window=window, shape=list(raw.shape), cv=cv, peak=255,
                  sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in (test, ref)}, scores={})
    for name, path in [("Reference", ref), ("Noisy", test), *predictions.items()]:
        a = load(path)
        if window == "ul256":
            a = a[:256, :256]
        item = score(a, reference, cv=cv)
        item["sha256"] = sha256(path.read_bytes()).hexdigest()
        if variant == "A" and window == "full" and cv == .5227 and name in TABLE2:
            item["table2_match_4dp"] = [round(item[k], 4) == t for k,t in
                zip(("delta_enl", "psnr", "ssim"), TABLE2[name])]
        if extra:
            n = raw/np.where(reference == 0, 1, reference)
            item["ratio"] = score(raw/np.where(a == 0, 1, a), n, 2., cv)
            item["restored"] = score(n*a, raw, 255., cv)
        result["scores"][name] = item
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=["A", "B"], default="A")
    parser.add_argument("--window", choices=["full", "ul256"], default="full")
    parser.add_argument("--cv", type=float, default=.5227, help="Use 1 for the released unscaled difference")
    parser.add_argument("--extra", action="store_true", help="Also evaluate ratio and restored image")
    parser.add_argument("--output", type=Path)
    parser.add_argument("files", nargs="*", help="ModelName=prediction.tif (or .npy)")
    args = parser.parse_args()
    predictions = {}
    for pair in args.files:
        name, sep, path = pair.partition("=")
        if not name or not path or name in ("Noisy", "Reference") or name in predictions:
            parser.error(f"Need a distinct model name and path: {pair}")
        predictions[name] = Path(path)
    metrics = evaluate(args.variant, predictions, args.window, args.cv, args.extra)
    body = json.dumps(metrics, allow_nan=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(body + "\n", encoding="utf-8")
    print(body)


if __name__ == "__main__":
    main()
