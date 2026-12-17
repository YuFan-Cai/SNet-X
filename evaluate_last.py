"""Evaluate the final epoch's B checkpoints on CP-SAR and ERS-1."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "Filter/SNet-X"))
from inference import EXAMPLES, load_model, predict
from train import read_band


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(3)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    records = {}
    for obj in ("single", "joint"):
        run = args.runs / ("B-"+obj)
        cfg = json.loads((run/"config.json").read_text(encoding="utf-8"))
        state = json.loads((run/"results.json").read_text(encoding="utf-8"))
        ckpt = run/"last.pth"
        key = sha256(ckpt.read_bytes()).hexdigest()
        if key != state["last"]["sha256"] or cfg["args"]["variant"] != "B" or cfg["args"]["objective"] != obj:
            raise ValueError(f"Inconsistent run {run}")
        records[obj] = dict(sha256=key, epoch=cfg["args"]["epochs"])
        model = load_model(ckpt, args.device)
        for tag, scene in (("CP", "cp-sar"), ("ERS", "ers-1")):
            x = torch.tensor(read_band(EXAMPLES[scene][0]), dtype=torch.float32)
            y = predict(model, x, tile_size=512).numpy()
            if not np.isfinite(y).all() or y.shape != tuple(x.shape):
                raise ValueError(f"Invalid prediction {obj} {tag}")
            np.save(dest/f"last-{obj}_{tag}.npy", y, allow_pickle=False)
        del model
    (dest/"checkpoints.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    subprocess.run([sys.executable, "-B", str(ROOT/"Judgement-Real/replicate_real.py"),
                    "--skip-raw", "--predictions", str(dest), "--output", str(dest/"real.json"),
                    "--teacher", "B", "--device", args.device, "--threads", "3"], check=True)


if __name__ == "__main__":
    main()
