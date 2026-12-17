"""V100 benchmark. Requires LegacyNet.py from the original network, einops and OpenCV."""
import argparse
import json
from pathlib import Path
import tempfile
import platform

import cv2
import torch

import Net
from benchmark import measure, errors
from train import ROOT, objective
from inference import load_model, predict
from experiment import step
from build_pairs import digest


def train_case(cls, init, batch, joint, amp, repeats, graph=False):
    model = cls().to("cuda")
    model.load_state_dict(init, strict=True)
    optimizer = torch.optim.Adam((model if joint else model.model_A).parameters(), lr=.001,
                                 fused=True, capturable=graph)
    def run():
        return step(model, optimizer, batch, joint, amp)
    first = run().cpu()
    g = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    if graph:
        for _ in range(3):
            run()
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            stats = run()
        timed = measure(captured.replay, torch.device("cuda"), repeats)
        if not torch.isfinite(stats).all():
            raise FloatingPointError("Graph divergence")
    else:
        timed = measure(run, torch.device("cuda"), repeats)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError("Non-finite model")
    timed.update(first_loss=first.tolist(), patches_s=len(batch)*1000/timed["median_ms"])
    return timed, g


@torch.inference_mode()
def inference_case(base, scene, repeats):
    dev = torch.device("cuda")
    src = base/"Data/Test"/scene
    path = base/"Filter/SNet-X/Weight/model_B.pth"
    model = load_model(path, dev)
    image = torch.tensor(cv2.imread(str(src), -1), device=dev, dtype=torch.float32)
    ref = predict(model, image)
    result = dict(shape=list(image.shape), sha256=digest(src), weight_sha256=digest(path))
    for name, tile in (("whole", 0), ("tile512", 512)):
        result[name] = measure(lambda: predict(model, image, tile), dev, repeats)
        result[name]["error"] = errors(predict(model, image, tile), ref)
        with tempfile.TemporaryDirectory() as folder:
            dst = str(Path(folder)/"output.tif")
            def io_run():
                x = torch.from_numpy(cv2.imread(str(src), -1).astype("float32"))
                y = predict(model, x, tile).numpy()
                if not cv2.imwrite(dst, y):
                    raise IOError("TIFF write failed")
            result[name]["with_read_transfer_write"] = measure(io_run, dev, repeats)
    half = model.half()
    result["fp16"] = measure(lambda: predict(half, image), dev, repeats)
    result["fp16"]["error"] = errors(predict(half, image), ref)
    return result


def main():
    import LegacyNet
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=10)
    args = p.parse_args()
    torch.manual_seed(42)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    data = args.root/"Data/Test/Virtual-SAR"
    x, y = [torch.tensor(cv2.imread(str(data/f"{s}-A.tiff"), -1)[:128, :128],
                         device="cuda", dtype=torch.float32) for s in ("Test", "Refer")]
    batch = torch.stack([a.unfold(0, 32, 32).unfold(1, 32, 32).reshape(16, 32, 32) for a in (x,y)], 1)
    result = dict(torch=str(torch.__version__), cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(), python=platform.python_version(),
                  cudnn=torch.backends.cudnn.version(), opencv=cv2.__version__, repeats=args.repeats,
                  training_batch="16 non-overlapping 32x32 pairs, upper-left 128^2 of Virtual-A, timing only")
    init = Net.Mixer().state_dict()
    for joint in (False, True):
        table = result["joint" if joint else "single"] = {}
        for name, model, amp, graph in (("legacy", LegacyNet.Mixer, False, False),
                                       ("folded", Net.Mixer, False, False),
                                       ("graph", Net.Mixer, False, True),
                                       ("amp_graph", Net.Mixer, True, True)):
            row, grad = train_case(model, init, batch, joint, amp, args.repeats, graph)
            if name == "legacy":
                reference = grad
            row["first_gradient_error"] = errors(grad, reference)
            table[name] = row
            print(joint, name, row, flush=True)
    for scene in ("CP-SAR/Test-RR.tiff", "ERS-1/Test-VV.tiff"):
        result[scene] = inference_case(args.root, scene, args.repeats)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
