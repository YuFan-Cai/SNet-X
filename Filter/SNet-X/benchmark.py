"""Compare optimized inference with the original SNet-X network.

From the root of a full Git clone, export the original Net.py by file ID:
python -c "import pathlib, subprocess; pathlib.Path('Filter/SNet-X/LegacyNet.py').write_bytes(subprocess.check_output(['git', 'cat-file', 'blob', '951e463b8c59e4a5efa8b6a8bbcbf86dca8a427c']))"
Install einops. Timings measure single-channel, batch-one, warm FP32 inference.
"""
import argparse
import json
import statistics
import time

import numpy as np
import torch

from inference import EXAMPLES, HERE, load_model, predict


def measure(run, device, repeats):
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    for _ in range(3):
        run()
    sync()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        initial = torch.cuda.memory_allocated(device)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        sync()
        times.append(1000 * (time.perf_counter() - start))
    stats = {"median_ms": statistics.median(times), "min_ms": min(times)}
    if device.type == "cuda":
        stats["extra_peak_MiB"] = (torch.cuda.max_memory_allocated(device) - initial) / (1024**2)
    return stats


def errors(actual, expected):
    delta = actual.double() - expected.double()
    return {"max_absolute": delta.abs().max().item(),
            "rmse": delta.square().mean().sqrt().item(),
            "relative_l2": (delta.norm() / expected.double().norm().clamp_min(1e-12)).item()}


@torch.inference_mode()
def main():
    import LegacyNet
    from train import read_band
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", choices=EXAMPLES, default="cp-sar")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--size", type=int, default=128, help="Centered square crop. 0 uses the entire raster.")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--check-tiles", type=int, default=0, help="Also compare tiled predictions, outside timing")
    args = parser.parse_args()
    if min(args.size, args.check_tiles) < 0 or args.repeats < 1:
        parser.error("Nonnegative sizes and at least one repeat are required")
    device = torch.device(args.device)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    path, variant = EXAMPLES[args.example]
    ckpt = HERE / "Weight" / f"model_{variant}.pth"
    image = read_band(path).astype(np.float32)
    if args.size:
        h, w = image.shape
        s = args.size
        if s > min(h, w):
            parser.error("Crop is larger than the test image")
        y, x = (h-s)//2, (w-s)//2
        image = np.ascontiguousarray(image[y:y+s, x:x+s])
    a = torch.from_numpy(image).to(device)
    old = LegacyNet.Mixer()
    old.load_state_dict(torch.load(ckpt, weights_only=True, map_location="cpu"), strict=True)
    old = old.eval().to(device)
    new = load_model(ckpt, device)
    batch = a[None]
    reference = lambda: old(batch, key=False).clamp_min_(0)[0]
    optimized = lambda: new(batch).clamp_min_(0)[0]
    expected = reference()
    actual = optimized()
    result = {"torch": str(torch.__version__), "device": torch.cuda.get_device_name(device)
              if device.type == "cuda" else str(device),
              "example": args.example, "checkpoint": ckpt.name,
              "shape": list(a.shape), "dtype": str(a.dtype), "repeats": args.repeats,
              "legacy": measure(reference, device, args.repeats),
              "optimized": measure(optimized, device, args.repeats),
              "diff": errors(actual, expected)}
    result["speedup"] = result["legacy"]["median_ms"] / result["optimized"]["median_ms"]
    if args.check_tiles:
        result["tiled_vs_whole"] = errors(predict(new, a, args.check_tiles), actual)
    print(json.dumps(result, allow_nan=False))
    if result["diff"]["relative_l2"] > 1e-4 or result.get("tiled_vs_whole", {}).get("relative_l2", 0) > 1e-4:
        raise AssertionError("FP32 relative error exceeded tolerance")


if __name__ == "__main__":
    main()
