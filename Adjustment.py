"""Generate B files in a separate directory. No changes to published A/B files."""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "Filter/SNet-X"))
from build_pairs import grayscale, make_b


def center2(x, cubic):
    """OpenCV x2 followed by the centered test crop, for float64 test images."""
    if x.ndim != 2 or x.dtype != np.float64 or not np.isfinite(x).all():
        raise ValueError("Expected a single finite float64 band")
    h, w = x.shape
    a = x
    for n in (w, h):
        # OpenCV samples (j+.5)/2-.5, with edge replication.
        idx = np.arange(n - n//2, n - n//2 + n)
        if cubic:
            base = (2*idx-1)//4
            q = np.take(a, base[:, None]+np.arange(-1,3), axis=1, mode="clip")
            weights = np.array([[-9, 67, 225, -27], [-27, 225, 67, -9]])/256.
            a = (q*weights[idx % 2]).sum(axis=-1).T
        else:
            a = a[:, idx//2].T
    return a


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT/"Data")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["train", "test", "both"], default="both")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.mode != "test":
        src, dst = args.data/"Train", args.output/"Train"
        names = sorted(p.name for p in (src/"Noisy_A").glob("*.jpg"))
        if not names or names != sorted(p.name for p in (src/"Clean_A").glob("*.jpg")):
            raise ValueError("Need paired A JPEGs with identical filenames")
        for k in ("Noisy_B", "Clean_B"):
            (dst/k).mkdir(parents=True)
        for name in names:
            pair = [grayscale((src/k/name).read_bytes()) for k in ("Noisy_A", "Clean_A")]
            for kind, blob in zip(("Noisy_B", "Clean_B"), make_b(*pair)):
                (dst/kind/name).write_bytes(blob)
        print("Training pairs (bottom-right crop)", len(names))
    if args.mode != "train":
        import rasterio
        src, dst = args.data/"Test/Virtual-SAR", args.output/"Test/Virtual-SAR"
        dst.mkdir(parents=True)
        for kind in ("Test", "Refer"):
            with rasterio.open(src/f"{kind}-A.tiff") as ds:
                if ds.count != 1:
                    raise ValueError("Expected one band")
                a = center2(ds.read(1).astype(np.float64), cubic=(kind=="Test"))
            with rasterio.open(dst/f"{kind}-B.tiff", "w", driver="GTiff", height=a.shape[0],
                               width=a.shape[1], count=1, dtype="float64") as ds:
                ds.write(a, 1)
        print("Test pair (center crop)", dst)


if __name__ == "__main__":
    main()
