"""Train SNet-X on paired Virtual-SAR images, retaining the original Mixer checkpoint layout."""
import argparse
import math
import random
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

import Net


ROOT = Path(__file__).resolve().parents[2]
PATCH = 32


def read_tiff(path):
    # The supplied validation rasters use float64 samples, unsupported by Pillow.
    try:
        import tifffile
    except ImportError:
        pass
    else:
        return tifffile.imread(path)
    try:
        import rasterio
    except ImportError:
        pass
    else:
        with rasterio.open(path) as src:
            if src.count != 1:
                raise ValueError(f"Expected one band in {path}")
            return src.read(1)
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Training requires a TIFF reader. Install tifffile, rasterio "
                           "or opencv-python-headless.") from exc
    band = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if band is None:
        raise ValueError(f"OpenCV could not read {path}. Check the file or install tifffile.")
    return band


def read_band(path):
    if path.suffix.lower() in {".tif", ".tiff"}:
        band = read_tiff(path)
    else:
        with Image.open(path) as img:
            band = np.asarray(img)
    if band.ndim != 2 or band.dtype.kind not in "uif":
        raise ValueError(f"Expected a real single-band image in {path}, got {band.shape} {band.dtype}")
    return band


def read_pair(noisy_path, clean_path, minimum):
    noisy, clean = read_band(noisy_path), read_band(clean_path)
    if noisy.shape != clean.shape or min(noisy.shape) < minimum:
        raise ValueError(f"Need matching images at least {minimum}x{minimum} for {noisy_path}: "
                         f"{noisy.shape}, {clean.shape}")
    return noisy, clean


def rotated_patch(pair, top, left, angle):
    """Sample only the requested crop of the original, zero-padded OpenCV rotation."""
    if angle % 360 == 0:
        return tuple(a[top:top+PATCH, left:left+PATCH].astype(np.float32) for a in pair)
    # For even sizes the original center is a pixel, unlike np.rot90's half-pixel center.
    h, w = pair[0].shape
    cy, cx = h // 2, w // 2
    y = np.arange(top, top + PATCH)[:, None] - cy
    x = np.arange(left, left + PATCH)[None, :] - cx
    if angle == 90:
        y, x = x, -y
    elif angle == 180:
        y, x = -y, -x
    elif angle == 270:
        y, x = -x, y
    else:
        raise ValueError("Expected a quarter-turn rotation")
    y, x = y + cy, x + cx
    valid = (y >= 0) & (y < h) & (x >= 0) & (x < w)
    y, x = y.clip(0, h - 1), x.clip(0, w - 1)
    return tuple(np.where(valid, a[y, x], 0).astype(np.float32) for a in pair)


class Pairs(Dataset):
    def __init__(self, root, variant):
        noisy, clean = root / f"Noisy_{variant}", root / f"Clean_{variant}"
        suffixes = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
        self.files = [(p, clean / p.name) for p in sorted(noisy.iterdir())
                      if p.is_file() and p.suffix.lower() in suffixes]
        if not self.files:
            raise ValueError(f"No training images found in {noisy}")
        for _, target in self.files:
            if not target.is_file():
                raise FileNotFoundError(target)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        pair = read_pair(*self.files[index], PATCH)
        h, w = pair[0].shape
        angle = random.choice((0, 90, 180, 270, 360, 720))
        return rotated_patch(pair, random.randint(0, h - PATCH), random.randint(0, w - PATCH), angle)


@torch.inference_mode()
def validate(model, noisy, reference):
    model.eval()
    estimate = model(noisy, key=False)
    mse = (estimate.double() - reference).square().mean().item()
    if not math.isfinite(mse):
        raise FloatingPointError("Non-finite validation loss")
    return 10 * math.log10(255**2 / mse) if mse else math.inf


def objective(model, image, label, joint=False, amp=False):
    """Eq. 6, interpreting each L2 as mean squared error, both paths differentiable."""
    with torch.autocast(image.device.type, enabled=amp):
        prediction = model(image, key=joint)
    if joint:
        master, slave = prediction
        agreement = (master.float() - slave.float()).square().mean()
    else:
        master = prediction
        agreement = image.new_zeros(())
    regression = (master.float() - label.float()).square().mean()
    return regression + agreement, regression, agreement


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", type=str.upper, choices=("A", "B"), default="A",
                        help="Virtual-SAR dataset variant, not a Mixer branch")
    parser.add_argument("--data-root", type=Path, default=ROOT / "Data")
    parser.add_argument("--output-dir", type=Path, help="Default: runs/<variant>-<timestamp>")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0, help="Use 2-6 for larger datasets")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--objective", choices=("single", "joint"), default="single",
                        help="Released single branch, or paper Eq. 6 with two MSE terms")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--amp", action="store_true", help="Use native CUDA mixed precision for training")
    args = parser.parse_args()
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("Use positive epochs/batch size and nonnegative workers")
    if args.amp and not cuda:
        parser.error("--amp requires CUDA")
    if device.type not in {"cpu", "cuda"} or (cuda and not torch.cuda.is_available()):
        parser.error("Choose cpu or an available CUDA device")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    data = Pairs(args.data_root / "Train", args.variant)
    if len(data) == 1:
        print("Only one training pair found. This run tests the pipeline, not paper accuracy.")
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                        pin_memory=cuda, persistent_workers=args.workers > 0)

    # Cache the original 256x256 upper-left validation window for the entire run.
    folder = args.data_root / "Test" / "Virtual-SAR"
    x, y = read_pair(folder / f"Test-{args.variant}.tiff", folder / f"Refer-{args.variant}.tiff", 256)
    noisy = torch.as_tensor(x[None, :256, :256], dtype=torch.float32, device=device)
    reference = torch.as_tensor(y[None, :256, :256], dtype=torch.float64, device=device)
    out = args.output_dir or Path("runs") / f"{args.variant}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    out.mkdir(exist_ok=True, parents=True)
    best_path, last_path = out / f"model_{args.variant}.pth", out / "last.pth"
    if best_path.exists() or last_path.exists():
        parser.error(f"Checkpoints already exist in {out}. Choose another --output-dir.")

    # A/B are dataset variants. The training objective selects the active branches.
    joint = args.objective == "joint"
    model = Net.Mixer().to(device)
    optimizer = torch.optim.Adam((model if joint else model.model_A).parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    best = validate(model, noisy, reference)
    # Initialization participates in selection even if every later score falls.
    torch.save(model.state_dict(), best_path)
    print(f"{len(data)} pairs, {device}, {args.objective}, AMP={args.amp}, initial PSNR={best:.4f} dB, output={out}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = torch.zeros(3, device=device)
        for img, label in loader:
            img = img.to(device, non_blocking=cuda)
            label = label.to(device, non_blocking=cuda)
            optimizer.zero_grad(set_to_none=True)
            loss, reg, agree = objective(model, img, label, joint, args.amp)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total.add_(torch.stack([loss, reg, agree]).detach() * len(img))
        score = validate(model, noisy, reference)
        if score >= best:
            best = score
            torch.save(model.state_dict(), best_path)
        scheduler.step()
        loss, reg, agree = (total / len(data)).tolist()
        print(f"Epoch {epoch}/{args.epochs}  loss={loss:.6g} regression={reg:.6g} agreement={agree:.6g}  "
              f"PSNR={score:.4f} dB  best={best:.4f} dB", flush=True)
    torch.save(model.state_dict(), last_path)


if __name__ == "__main__":
    main()
