"""Run one released SNet-X model on an example or a single-band GeoTIFF."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from inference import EXAMPLES, HERE, load_model, predict


def main():
    import rasterio
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--example", choices=EXAMPLES, default="virtual-a")
    source.add_argument("--input", type=Path, help="Single-band linear data in the training units")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--variant", choices=["A", "B"])
    weights.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--tile-size", type=int, default=512, help="Core size in pixels, 0 for a single pass")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fp16", action="store_true", help="Optional CUDA FP16 forward. Output TIFF remains float32")
    args = parser.parse_args()
    if args.tile_size < 0:
        parser.error("--tile-size cannot be negative")
    if args.input and not (args.variant or args.checkpoint):
        parser.error("Select --variant A/B or --checkpoint for a custom input")
    example, variant = EXAMPLES[args.example]
    source_path = args.input or example
    checkpoint = args.checkpoint or HERE / "Weight" / ("model_" + (args.variant or variant) + ".pth")
    output = args.output or Path("outputs") / (source_path.stem + "-snet-x.tif")
    if output.resolve() in (source_path.resolve(), checkpoint.resolve()):
        parser.error("Choose an output distinct from the input and checkpoint")
    if output.exists() and not args.overwrite:
        parser.error(f"{output} already exists. Choose another path or use --overwrite.")
    with rasterio.open(source_path) as src:
        if src.count != 1 or src.dtypes[0].startswith("complex"):
            parser.error("Expected a real, single-band raster. Process each polarization separately.")
        valid = src.read_masks(1) > 0
        array = src.read(1, out_dtype="float32")
        valid &= np.isfinite(array)
        if not valid.any():
            parser.error("No valid pixels")
        array[~valid] = 0
        profile = dict(driver="GTiff", height=src.height, width=src.width, count=1,
                       dtype="float32", crs=src.crs, transform=src.transform, compress="deflate")
    model = load_model(checkpoint, args.device)
    device = next(model.parameters()).device
    if args.fp16:
        if device.type != "cuda":
            parser.error("--fp16 requires CUDA")
        model.half()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    result = predict(model, torch.from_numpy(array), args.tile_size).float().numpy()
    elapsed = time.perf_counter() - start
    if not np.isfinite(result[valid]).all():
        raise ValueError("Non-finite prediction. Check input scale and checkpoint.")
    if not valid.all():
        result[~valid] = np.nan
        profile["nodata"] = np.nan
    output.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output, "w", **profile) as dst:
        dst.write(result, 1)
    print(f"{source_path.name} -> {output} | {checkpoint.name}, {device}, "
          f"{next(model.parameters()).dtype}, {elapsed:.4f} s including device transfers")


if __name__ == "__main__":
    main()
