"""Single-channel SNet-X inference without constructing a dense patch matrix."""
from pathlib import Path

import torch

import Net

HERE = Path(__file__).resolve().parent
TEST = HERE.parents[1] / "Data" / "Test"
EXAMPLES = {
    "cp-sar": (TEST / "CP-SAR/Test-RR.tiff", "B"),
    "ers-1": (TEST / "ERS-1/Test-VV.tiff", "B"),
    "sentinel-1a": (TEST / "Sentinel-1A/Test-VH.tiff", "A"),
    "virtual-a": (TEST / "Virtual-SAR/Test-A.tiff", "A"),
    "virtual-b": (TEST / "Virtual-SAR/Test-B.tiff", "B"),
}


def load_model(path, device="cpu"):
    # The A/B in model_{A,B}.pth describes the training dataset. Both files
    # use the internal model_A branch at inference (legacy Mixer key=False).
    state = torch.load(path, weights_only=True, map_location="cpu")
    model = Net.Apply()
    active = {k: v for k, v in state.items() if not k.startswith("model_B.")}
    model.load_state_dict(active, strict=True)
    return model.fused().to(device)


@torch.inference_mode()
def predict(model, image, tile_size=0):
    """Process [H, W] on the model device. Return on the original device.

    Crop each tile to its valid core. Only true image boundaries use the
    network's layer-wise replication padding. No external zero padding.
    """
    if image.ndim != 2 or not image.numel():
        raise ValueError("Expected a nonempty single-band H by W image")
    if tile_size < 0:
        raise ValueError("tile_size must be nonnegative")
    param = next(model.parameters())
    height, width = image.shape
    step = tile_size or max(height, width)
    halo = model.halo
    if step >= max(height, width):
        return model(image.to(param)[None])[0].clamp_min_(0).to(image.device)
    out = torch.empty_like(image, dtype=param.dtype)
    for y in range(0, height, step):
        y0, y1 = max(0, y - halo), min(height, y + step + halo)
        for x in range(0, width, step):
            x0, x1 = max(0, x - halo), min(width, x + step + halo)
            prediction = model(image[y0:y1, x0:x1].to(param)[None])[0]
            core = out[y:y+step, x:x+step]
            v, u = y - y0, x - x0
            core.copy_(prediction[v:v+core.size(0), u:u+core.size(1)].clamp_min_(0))
    return out
