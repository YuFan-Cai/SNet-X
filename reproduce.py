"""Run the Table 2 and Table 3 measurements on the published scenes.

From the repository root install torch, numpy, scipy, Pillow and rasterio.
Run python reproduce.py --output outputs/published --export-mat for SNet-X.
Use --baselines to add the outputs of Filter/paper_baselines.py. Lee is
corrected by default. Select Lee-legacy explicitly in paper_baselines.py
to reconstruct the original Lee row. Each result keeps its method name.
Use --runs to include best checkpoints trained by experiment.py.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
HERE = ROOT / "Filter/SNet-X"
sys.path.insert(0, str(HERE))
from inference import EXAMPLES, load_model, predict
from train import read_band
from virtual_metrics import evaluate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--baselines", type=Path, help="Folder with METHOD_A.npy, METHOD_CP.npy, etc.")
    p.add_argument("--runs", type=Path, help="Folder containing A-single, A-joint, B-single and B-joint")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--tile-size", type=int, default=512)
    p.add_argument("--skip-teacher", action="store_true")
    p.add_argument("--export-mat", action="store_true")
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    if args.threads < 1 or args.tile_size < 0:
        p.error("Use positive threads and a nonnegative tile size")
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    pred = out / "predictions"
    pred.mkdir()
    records = dict(torch=str(torch.__version__), numpy=np.__version__, device=args.device,
                   tile=args.tile_size, checkpoints={})
    for v in "AB":
        sources = {"SNet-X": HERE/f"Weight/model_{v}.pth"}
        if args.runs:
            for kind in ("single", "joint"):
                run = args.runs / f"{v}-{kind}"
                info = json.loads((run/"results.json").read_text(encoding="utf-8"))
                checkpoint = run/"best.pth"
                if sha256(checkpoint.read_bytes()).hexdigest() != info["best"]["sha256"]:
                    raise ValueError(f"Checkpoint hash mismatch in {run}")
                sources["retrained-"+kind] = checkpoint
        scenes = {v: "virtual-"+v.lower()}
        if v == "B":
            scenes.update(CP="cp-sar", ERS="ers-1")
        for name, checkpoint in sources.items():
            records["checkpoints"][name+"_"+v] = sha256(checkpoint.read_bytes()).hexdigest()
            net = load_model(checkpoint, args.device)
            for case, key in scenes.items():
                src = EXAMPLES[key][0]
                x = torch.from_numpy(read_band(src).astype(np.float32))
                result = predict(net, x, args.tile_size).numpy()
                if result.shape != tuple(x.shape) or not np.isfinite(result).all():
                    raise ValueError(f"Invalid prediction {name} {case}")
                np.save(pred/f"{name}_{case}.npy", result, allow_pickle=False)
            del net
        paths = {name: pred/f"{name}_{v}.npy" for name in sources}
        if args.baselines:
            lee = [name for name in ("Lee", "Lee-legacy", "Lee-fixedCV")
                   if (args.baselines/f"{name}_A.npy").is_file()]
            if not lee:
                raise FileNotFoundError("Missing Lee or Lee-legacy predictions")
            for method in (*lee, "POAC", "MuLoG-BM3D", "deSpeckNet"):
                paths[method] = args.baselines/f"{method}_{v}.npy"
                for tag in (v,"CP","ERS"):
                    if not (args.baselines/f"{method}_{tag}.npy").is_file():
                        raise FileNotFoundError(f"Missing {method}_{tag}.npy")
        metrics = evaluate(v, paths)
        (out/f"virtual_{v}.json").write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
        for method, row in metrics["scores"].items():
            print(v, method, row["delta_enl"], row["psnr"], row["ssim"], flush=True)
    (out/"run.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    command = [sys.executable, "-B", str(ROOT/"Judgement-Real/replicate_real.py"),
               "--predictions", str(pred), "--output", str(out/"real.json"),
               "--threads", str(args.threads), "--device", args.device]
    if args.export_mat:
        command.extend(["--export-mat", str(out/"mats")])
    if args.baselines:
        command.extend(["--predictions", str(args.baselines)])
    command.append("--teacher")
    if not args.skip_teacher:
        command.append("B")
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
