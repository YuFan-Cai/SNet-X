"""Recompute IGARSS 2023 Table 3 from whole CP-SAR and ERS-1 arrays.

Inputs under --predictions are named METHOD_CP.npy and METHOD_ERS.npy.
--inference accepts the SNet-X TIFFs produced for the released weights.
Output JSON retains the raw components, file hashes and permutation trials.
Test scenes use repository-relative paths. Predictions use filenames only.
"""
import argparse
import hashlib
import importlib.util
import io
import json
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SCENES = {"CP": ("CP-SAR", "RR"), "ERS": ("ERS-1", "VV")}
PAPER = {  # [M_CP, M_ERS, TN_CP, TN_ERS] in Table 3. Raw M is infinite.
    "Raw": [None, None, 0.0003, 0.0078],
    "POAC": [71.73, 258.18, 0., 0.],
    "MuLoG-BM3D": [50.07, 86.38, 0.0132, 0.0100],
    "deSpeckNet": [69.41, 80.07, 0.5058, 0.9499],
    "SNet-X": [24.47, 79.16, 0.9074, 0.9770],
}


def read(path):
    if path.suffix == ".npy":
        array = np.load(path, allow_pickle=False)
    else:
        try:
            import rasterio
        except ImportError:
            import cv2
            array = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if array is None:
                raise ValueError(f"Could not read {path}")
        else:
            with rasterio.open(path) as ds:
                if ds.count != 1:
                    raise ValueError(f"Expected single-band image: {path}")
                array = ds.read(1)
    if array.ndim != 2 or not np.isrealobj(array) or not np.isfinite(array).all():
        raise ValueError(f"Expected finite 2-D real array: {path}")
    return array.astype(np.float64)


def block_stats(x, size=25):
    """Match blkproc with bottom/right partial blocks followed by (1:end-1,1:end-1)."""
    h, w = [(d - 1) // size for d in x.shape]
    if not (h and w):
        raise ValueError("M requires more than 25 pixels on each side")
    blocks = x[:h*size, :w*size].reshape(h, size, w, size)
    mean = blocks.mean(axis=(1, 3))
    with np.errstate(divide="ignore", invalid="ignore"):
        enl = 0.2732 * mean**2 / blocks.var(axis=(1, 3), ddof=1)
    return mean, enl


def homogeneity(q, offset=25):
    """GLCMFeatures.m uses the inverse difference moment. Symmetry cancels."""
    d = offset
    hist = np.zeros(32, dtype=np.int64)
    for a, b in ((q[:, :-d], q[:, d:]), (q[d:, :-d], q[:-d, d:]),
                 (q[d:], q[:-d]), (q[d:, d:], q[:-d, :-d])):
        hist += np.bincount(np.abs(a-b).ravel(), minlength=32)
    return float((hist / (1 + np.arange(32)**2)).sum() / hist.sum())


def m_index(noisy, output, seed=42, trials=10):
    """Port of ENL_Mean_Estimator.m lines 344-475, GUI startup settings.

    Evaluation.py: EPD changes exact zeros to 1 before exporting to MATLAB.
    The shuffle generator is NumPy PCG64. Also give the analytical mean
    homogeneity over *all* permutations, sampling without replacement.
    """
    noisy = np.where(noisy == 0, 1., noisy)
    output = np.where(output == 0, 1., output)
    ratio = noisy / output
    _, ne = block_stats(noisy)
    rm, re = block_stats(ratio)
    use = (ne >= 0.95) & (ne <= 1.05)
    info = {"blocks": int(use.sum())}
    if not use.any():
        return {**info, "M": None, "status": "no_homogeneous_blocks"}
    enl = np.mean(np.abs(ne[use]-re[use])/ne[use])
    mu = np.mean(np.abs(1-rm[use]))
    residual = 50 * (enl + mu)
    if not np.isfinite(residual) or np.ptp(ratio) == 0:
        return {**info, "M": None, "status": "infinite_or_undefined"}
    # MATLAB graycomatrix(..., 'GrayLimits', [], 'NumLevels', 32).
    slope = 32 / np.ptp(ratio)
    q = (np.floor(ratio*slope + (1 - slope*ratio.min()))-1).clip(0, 31).astype(np.int8)
    h = homogeneity(q)
    rng = np.random.default_rng(seed)
    v = q.ravel(order="F")
    perm = [homogeneity(rng.permutation(v).reshape(q.shape, order="F"))
            for _ in range(trials)]
    counts = np.bincount(v, minlength=32).astype(np.float64)
    dist = np.subtract.outer(np.arange(32), np.arange(32))
    expected = ((np.outer(counts, counts)/(1+dist**2)).sum()-v.size)/(v.size*(v.size-1))

    def score(shuffled):
        return float(0.5*residual + 5000*abs(h-shuffled)/shuffled)

    return {**info, "M": score(np.mean(perm)), "M_at_expected_H": score(expected),
            "residual": float(residual), "enl_rel": float(enl), "mean_abs": float(mu),
            "H": h, "H_shuffles": perm, "H_expected": float(expected), "status": "ok"}


def load_teacher(variant, device):
    import torch
    folder = HERE / "TeacherNet"
    spec = importlib.util.spec_from_file_location("teacher_model", folder / "model.py")
    net = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(net)
    model = net.Apply()
    joined = io.BytesIO()
    for part in sorted((folder / "Weight").glob(f"model_{variant}.zip.*")):
        joined.write(part.read_bytes())
    with zipfile.ZipFile(joined) as z:
        data = z.read(f"model_{variant}.pth")
    joined.close()
    state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    model.load_state_dict({k: v for k, v in state.items() if k.startswith("model_A.")}, strict=True)
    return model.eval().to(device, memory_format=torch.channels_last), hashlib.sha256(data).hexdigest()


def classify(model, image):
    import torch
    device = next(model.parameters()).device
    with torch.inference_mode():
        x = torch.tensor(image[None], dtype=torch.float32, device=device)
        labels = model(x).softmax(dim=1).argmax(dim=1)
        counts = torch.bincount(labels.ravel(), minlength=3).cpu().tolist()
    return {k: n/image.size for k, n in zip(["Noisy", "Clean", "Smooth"], counts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, action="append", default=[])
    parser.add_argument("--methods", nargs="+", help="Only score these methods from prediction folders")
    parser.add_argument("--inference", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--export-mat", type=Path, help="Write I/F pairs for independent MATLAB verification")
    parser.add_argument("--teacher", nargs="*", choices=["A", "B"], default=["B", "A"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", default=4, type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--skip-raw", action="store_true")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("At least one shuffle is required.")
    result = {"seed": args.seed, "trials": args.trials, "numpy": np.__version__,
              "device": args.device, "weights_sha256": {}, "scenes": {}}
    # Keep the original paths for TeacherNet without including them in the JSON.
    inputs = []
    for idx, (tag, (scene, pol)) in enumerate(SCENES.items()):
        source = HERE.parent / "Data/Test" / scene / f"Test-{pol}.tiff"
        noisy = read(source)
        ne = block_stats(noisy)[1]
        source_id = source.relative_to(HERE.parent).as_posix()
        result["scenes"][tag] = {"source": source_id, "shape": list(noisy.shape),
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "blocks_yx_0based": np.argwhere((ne >= .95) & (ne <= 1.05)).tolist()}
        files = {} if args.skip_raw else {"Raw": source}
        if args.inference:
            files["SNet-X"] = args.inference / f"{scene}-{pol}-SNet-X.tif"
        for folder in args.predictions:
            if not folder.is_dir():
                parser.error(f"Missing input folder: {folder}")
            for path in sorted(folder.glob(f"*_{tag}.npy")):
                name = path.stem.rsplit("_", 1)[0]
                if args.methods and name not in args.methods:
                    continue
                if name in files:
                    parser.error(f"Duplicate {tag} method {name}")
                files[name] = path
        for name, path in files.items():
            predicted = read(path)
            if noisy.shape != predicted.shape:
                raise ValueError(f"Shape mismatch: {path}")
            target = PAPER.get(name, [None]*4)
            if args.export_mat and name != "Raw":
                from scipy.io import savemat
                args.export_mat.mkdir(parents=True, exist_ok=True)
                savemat(args.export_mat / f"{name}_{tag}.mat", {"I": noisy, "F": predicted})
            row = {"scene": tag, "method": name, "file": source_id if path == source else path.name,
                   "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                   "M_paper": target[idx], "TN_paper": target[idx+2],
                   "zero_count": int((predicted == 0).sum()),
                   "negative_count": int((predicted < 0).sum()),
                   "metrics": m_index(noisy, predicted, args.seed, args.trials)}
            print(scene, name, "M", row["metrics"]["M"], flush=True)
            inputs.append((path, row))
    if not inputs:
        parser.error("No files to evaluate.")
    result["results"] = [row for _, row in inputs]
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    save()
    if args.teacher:
        import torch
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_num_threads(args.threads)
        result.update(torch=torch.__version__, threads=torch.get_num_threads())
        for variant in args.teacher:
            model, digest = load_teacher(variant, args.device)
            result["weights_sha256"][variant] = digest
            for path, row in inputs:
                scores = classify(model, read(path))
                row["teacher_"+variant] = scores
                print(row["scene"], row["method"], "TN", variant, scores["Clean"], flush=True)
                save()
            del model


if __name__ == "__main__":
    main()
