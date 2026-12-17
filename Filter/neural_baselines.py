"""Strict inference with the neural baselines in this release.

Run from any directory with NumPy, PyTorch and tifffile or rasterio.
Default: all A checkpoints on Virtual-SAR-A. Other cases skip unavailable
checkpoints explicitly. No normalization is estimated from individual tiles.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "Data/Test"
CASES = {
    "A": ("A", DATA / "Virtual-SAR/Test-A.tiff"),
    "B": ("B", DATA / "Virtual-SAR/Test-B.tiff"),
    "Sentinel": ("A", DATA / "Sentinel-1A/Test-VH.tiff"),
    "CP": ("B", DATA / "CP-SAR/Test-RR.tiff"),
    "ERS": ("B", DATA / "ERS-1/Test-VV.tiff"),
}
# Class names and sufficient context (pixels per side). The two pooling
# models also need tile origins on the same 4-pixel grid as the whole image.
METHODS = {
    "deSpeckNet": ("deSpeckNet", 17),
    "SAR-DRN": ("DRN", 16),
    "SAR-CNN": ("DnCNN", 17),
    "ID-CNN": ("IDCNN", 8),
    "MONet": ("MONet", 17),
    "DoPAMINE": ("DPNet", 21),
    "SAR2SAR": ("S2S_L", 20),
    "Noise2Noise": ("N2N_L", 20),
    "Speckle2Void": ("Speckle2Void", 35),
    "SD-Net": ("SDNet", 45),  # 5 (FCN) + 2 + 12 x 3 + 2
}
NORMALIZED = {"ID-CNN", "DoPAMINE", "Noise2Noise", "SAR2SAR", "Speckle2Void"}
EPS = 1.e-7
CLIP = 500000.


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_image(path):
    try:
        from tifffile import imread
    except ImportError:
        import rasterio
        with rasterio.open(path) as src:
            if src.count != 1:
                raise ValueError(f"Expected a single band in {path}")
            return src.read(1)
    return imread(path)


def checkpoint(method, variant):
    return HERE / method / "Weight" / f"model_{variant}.pth"


def load_model(method, variant, device):
    if method not in METHODS or variant not in ("A", "B"):
        raise ValueError((method, variant))
    file = checkpoint(method, variant)
    if not file.is_file():
        raise FileNotFoundError(file)
    src = "train.py" if method == "deSpeckNet" else "model.py"
    spec = importlib.util.spec_from_file_location(method, HERE / method / src)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    net = getattr(module, METHODS[method][0])()
    state = torch.load(file, weights_only=True, map_location="cpu")
    net.load_state_dict(state, strict=True)
    return net.eval().to(device)


def forward(method, model, x):
    # Preserve the distinct signs of the public residuals.
    if method == "deSpeckNet":
        return model.fcn_clean(x[:, None])[:, 0]
    if method == "SAR-DRN":
        return x - model(x)
    if method in {"SAR-CNN", "SD-Net", "SAR2SAR"}:
        z = torch.log(x + EPS)
        return (z + model(z) if method == "SAR2SAR" else z - model(z)).exp()
    if method == "DoPAMINE":
        affine = model(x)
        return affine[:, 0] * x + affine[:, 1]
    if method == "Speckle2Void":
        parameters = model(x, 1)
        alpha = parameters[:, 0] + 1
        # L=1, as in the released train.py and test.py.
        return (parameters[:, 1] + x) / (1 + alpha - 1 + EPS)
    out = model(x)
    return (out + 1) / 2 if method == "ID-CNN" else out


@torch.inference_mode()
def predict(method, model, image, tile_size=192):
    if (tile_size < 0 or image.ndim != 2 or not image.size or np.iscomplexobj(image)
            or not np.isfinite(image).all() or image.min() < 0):
        raise ValueError("Expected a finite nonnegative single band and a nonnegative tile size")
    height, width = image.shape
    if method in {"SAR2SAR", "Noise2Noise"} and any(v % 4 for v in (tile_size, height, width)):
        raise ValueError(f"{method} requires tile and image dimensions divisible by 4")
    device = next(model.parameters()).device
    halo = METHODS[method][1]
    step = tile_size or max(height, width)
    scene = image.astype(np.float64)
    if method == "Speckle2Void":
        scene[scene > CLIP] = np.median(scene)
    if method in NORMALIZED:
        low = float(scene.min())
        span = float(scene.max()) - low
        scene = (scene - low) / (span or 1.)
        if method == "ID-CNN":
            scene = scene * 2 - 1
    if method == "MONet":
        # All 17 layers are valid convolutions. Pad at true boundaries only.
        scene = np.pad(np.where(scene == 0, EPS, scene), halo, mode="edge")
    src = torch.from_numpy(scene.astype(np.float32))
    result = torch.empty((height, width), dtype=torch.float32)
    for y in range(0, height, step):
        for x in range(0, width, step):
            dst = result[y:y+step, x:x+step]
            if method == "MONet":
                tile = src[y:y+step+2*halo, x:x+step+2*halo]
                dy = dx = 0
            else:
                top, left = max(0, y-halo), max(0, x-halo)
                tile = src[top:y+step+halo, left:x+step+halo]
                dy, dx = y-top, x-left
            raw = forward(method, model, tile[None].to(device))[0]
            dst.copy_(raw[dy:dy+dst.size(0), dx:dx+dst.size(1)])
    if method in NORMALIZED:
        result.mul_(span).add_(low)
    if not torch.isfinite(result).all():
        raise FloatingPointError(f"Non-finite output from {method}")
    out = result.clamp_min_(0).numpy()
    if method == "Speckle2Void":
        out = out.clip(max=CLIP).astype(np.float64)
        out[image > CLIP] = image[image > CLIP]
    return out


def main(only=None):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    parser = argparse.ArgumentParser(description=f"Run {only} with the released weights." if only else __doc__)
    defaults = {"deSpeckNet": "ERS", "MONet": "Sentinel", "SAR-DRN": "Sentinel"}
    parser.add_argument("--cases", nargs="+", choices=CASES, default=[defaults.get(only, "A")])
    if only:
        parser.set_defaults(methods=[only])
    else:
        parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--tile-size", type=int, default=192, help="0 for a single forward pass")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path(".") if only else Path("outputs/neural"))
    parser.add_argument("--format", choices=("npy","tiff"), default="tiff" if only else "npy")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.threads < 1 or args.tile_size < 0:
        parser.error("Expected positive threads and nonnegative tile size")
    if any(m in {"Noise2Noise", "SAR2SAR"} for m in args.methods) and args.tile_size % 4:
        parser.error("Choose a tile size divisible by four for the pooling models")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    executed = 0
    for case in args.cases:
        variant, path = CASES[case]
        scene = read_image(path)
        audit = dict(case=case, variant=variant, input_sha256=sha(path), numpy=np.__version__,
                     torch=torch.__version__, device=str(device), tile_size=args.tile_size,
                     shape=list(scene.shape), methods={}, missing_checkpoints=[])
        if device.type == "cuda":
            audit["gpu"] = torch.cuda.get_device_name(device)
        report = args.output / f"{only or 'neural'}_{case}.json"
        if report.exists() and not args.overwrite:
            raise FileExistsError(report)
        for method in args.methods:
            file = checkpoint(method, variant)
            if not file.is_file():
                audit["missing_checkpoints"].append(file.relative_to(HERE).as_posix())
                print(f"Skipping {method} on {case}, missing {file}", flush=True)
                continue
            suffix = {"A":"Virtual-SAR-A", "B":"Virtual-SAR-B", "CP":"CP-SAR",
                      "ERS":"ERS-1", "Sentinel":"Sentinel-1A"}[case]
            dest = args.output / (f"{method}_{case}.npy" if args.format=="npy"
                                  else f"{method}-{suffix}.tiff")
            if dest.exists() and not args.overwrite:
                raise FileExistsError(dest)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            net = load_model(method, variant, device)
            result = predict(method, net, scene, args.tile_size)
            del net
            if args.format == "npy":
                np.save(dest, result, allow_pickle=False)
            else:
                result = result.astype(np.float64)
                try:
                    from tifffile import imwrite
                except ImportError:
                    import rasterio
                    with rasterio.open(path) as source:
                        profile = source.profile.copy()
                    profile.update(count=1, dtype="float64", driver="GTiff")
                    with rasterio.open(dest, "w", **profile) as dst:
                        dst.write(result, 1)
                else:
                    imwrite(dest, result)
            record = dict(weights_sha256=sha(file), output_sha256=sha(dest),
                          halo=METHODS[method][1], dtype=str(result.dtype))
            if device.type == "cuda":
                record["peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
            audit["methods"][method] = record
            executed += 1
            print(dest, flush=True)
        report.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    if not executed:
        raise SystemExit("No requested checkpoint is present.")


if __name__ == "__main__":
    main()
