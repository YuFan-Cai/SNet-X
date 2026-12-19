"""Compare deployment precision and memory layout on all four paper scenes."""
import argparse
from functools import partial
import json
from pathlib import Path

import torch
from benchmark import errors, measure
from inference import HERE, EXAMPLES, load_model, predict
from train import read_band
from virtual_metrics import score


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeats", type=int, default=12)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    summary = {"torch": str(torch.__version__), "device": torch.cuda.get_device_name(),
               "repeats": args.repeats, "scenes": {}}
    for name in ("virtual-a", "virtual-b", "cp-sar", "ers-1"):
        src, v = EXAMPLES[name]
        image = torch.as_tensor(read_band(src), device=device, dtype=torch.float32)
        weights = HERE / f"Weight/model_{v}.pth"
        ref = predict(load_model(weights, device), image)
        rows = summary["scenes"][name] = {}
        label = read_band(src.with_name("Refer-"+v+".tiff")) if name.startswith("virtual") else None
        for precision in ("fp32", "fp16"):
            for layout in ("nchw", "channels_last"):
                model = load_model(weights, device)
                if precision == "fp16":
                    model.half()
                if layout == "channels_last":
                    model.to(memory_format=torch.channels_last)
                result = predict(model, image)
                if not torch.isfinite(result).all():
                    raise FloatingPointError(name)
                row = measure(partial(predict, model, image), device, args.repeats)
                row["error"] = errors(result, ref)
                if label is not None:
                    row["metrics"] = score(result.float().cpu().numpy(), label)
                rows[precision+"_"+layout] = row
                print(name, precision, layout, row["median_ms"], row["error"]["relative_l2"], flush=True)
                del model
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
