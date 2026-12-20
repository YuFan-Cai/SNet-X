"""Make SNet-X training arrays from paired JPGs or reconstruct *proxy* pairs.

    python build_pairs.py --dataport virtual_sar_training_set.zip --output original
    python build_pairs.py --nwpu NWPU-RESISC45.zip --output pairs --workers 4
    python build_pairs.py --paired Data/Train --output fixture --allow-subset

The third command verifies the public one-pair fixture. For a complete
archive, specify its extracted --clean-dir and --noisy-dir instead. No
reconstructed sample is presented as an original Virtual-SAR observation.
"""
import argparse
import hashlib
import io
import json
import multiprocessing as mp
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import PIL
from PIL import Image


# Original bytes in Data/Train/*/00156.jpg.
FIXTURE = {
    "Noisy_A": "a8e623a0944ecf08d4e5edbcfe1477124ea1c6d4641a060bb2f7d00608570f64",
    "Clean_A": "eae11b082c89e112676a80ef358cbfcc2c214428bd6da5954afd5b371145189e",
    "Noisy_B": "e4d3340218ebcce671fab3dbefce5839f6bf0dfd2ffb01b84800d654ef7c9ade",
    "Clean_B": "402de39478c530d7231177c036e8c87849d79218f198636311121589f030f17e",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def report_args(args):
    """Keep experiment settings, omitting machine-specific paths from shared reports."""
    return {k: v for k, v in vars(args).items() if not isinstance(v, Path)}


def jpeg(x, quality):
    stream = io.BytesIO()
    Image.fromarray(x).save(stream, "JPEG", quality=quality)
    return stream.getvalue()


def grayscale(blob, convert=False):
    with Image.open(io.BytesIO(blob)) as im:
        if im.size != (256, 256) or (not convert and im.mode != "L"):
            raise ValueError(f"Unexpected image geometry or mode {im.size}, {im.mode}")
        return np.array(im.convert("L") if convert else im)


def cubic2_bottom_right(x):
    """OpenCV INTER_CUBIC x2 with replicate borders, restricted to [256:,256:]."""
    # Two phases of the separable kernel, a=-0.75, scaled by 256.
    # Keep two pixels of context on the left and top of the source quadrant.
    q = np.pad(x[126:, 126:].astype(np.int32), ((0, 2), (0, 2)), mode="edge")
    for _ in range(2):
        a, b, c, d, e = (q[:, i:i+128] for i in range(5))
        u = np.empty((q.shape[0], 256), dtype=np.int32)
        u[:, 0::2] = -9*a + 67*b + 225*c - 27*d
        u[:, 1::2] = -27*b + 225*c + 67*d - 9*e
        q = u.T
    return np.rint(q / 65536.).clip(0, 255).astype(np.uint8)


def make_b(noisy, clean):
    # Adjustment.py mode 0, different from mode 1's centered test crop.
    return (jpeg(cubic2_bottom_right(noisy), 95),
            jpeg(clean[128:, 128:].repeat(2, 0).repeat(2, 1), 95))


def synthetic(gray, seed, index, distribution, variance):
    # Seed by stable source index, independently of worker count or scheduling.
    rng = np.random.Generator(np.random.PCG64([seed, index]))
    if distribution == "normal":
        gain = rng.normal(1, np.sqrt(variance), gray.shape)
    else:
        radius = np.sqrt(3 * variance)
        gain = rng.uniform(1-radius, 1+radius, gray.shape)
    noisy = np.rint(gray * gain).clip(0, 255).astype(np.uint8)
    return jpeg(noisy, 75), jpeg(gray, 75)


def setup(opts):
    global ARGS, ARCHIVE
    ARGS = opts
    ARCHIVE = ZipFile(opts.nwpu or opts.dataport) if opts.nwpu or opts.dataport else None


def build(item):
    index, name = item
    row = {"row": index, "source": Path(name).name}
    if ARGS.dataport:
        pair = tuple(ARCHIVE.read(d + "/" + name) for d in ("noisy_1c", "clean_1c"))
    elif ARGS.nwpu:
        gray = grayscale(ARCHIVE.read(name), convert=True)
        variance = ARGS.variances[(index % 700) * len(ARGS.variances) // 700]
        row["variance"] = variance
        pair = synthetic(gray, ARGS.seed, index, ARGS.noise, variance)
    else:
        pair = tuple((p / name).read_bytes() for p in (ARGS.noisy_dir, ARGS.clean_dir))
    a = np.stack([grayscale(blob) for blob in pair])
    b_files = make_b(*a)
    b = np.stack([grayscale(blob) for blob in b_files])
    if not ARGS.nwpu or index == 155:
        row["jpeg_sha256"] = {k: hashlib.sha256(blob).hexdigest()
                              for k, blob in zip(FIXTURE, pair + b_files)}
    if not ARGS.nwpu and name == "00156.jpg":
        matches = {k: row["jpeg_sha256"][k] == v for k, v in FIXTURE.items()}
        if not all(matches.values()):
            raise ValueError(f"Public 00156.jpg A/B bytes differ: {row['jpeg_sha256']}")
        row["fixture_match"] = matches
        row["public_fixture_verified"] = all(matches.values())
        print("Public 00156.jpg exact matches", matches, flush=True)
    return row, a, b


def list_inputs(args):
    if args.dataport:
        names = [f"{i:05d}.jpg" for i in range(1, 31501)]
        with ZipFile(args.dataport) as z:
            for d in ("clean_1c", "noisy_1c"):
                entries = sorted(n for n in z.namelist() if n.startswith(d+"/") and n.endswith(".jpg"))
                if entries != [d+"/"+n for n in names]:
                    raise ValueError(f"Expected 31,500 distinct sequential JPEG files in {d}")
        return names
    if args.nwpu:
        with ZipFile(args.nwpu) as z:
            names = sorted(n for n in z.namelist() if n.lower().endswith(".jpg"))
        if len(names) != 31500 or len({Path(n).parent.name for n in names}) != 45:
            raise ValueError("Expected the full 45-class NWPU archive")
        for i, name in enumerate(names):
            if Path(name).stem != f"{Path(name).parent.name}_{i%700+1:03d}":
                raise ValueError(f"Unexpected NWPU filename or ordering {name}")
        return names
    if args.paired:
        args.noisy_dir, args.clean_dir = args.paired / "Noisy_A", args.paired / "Clean_A"
    clean, noisy = (sorted(p.name for p in d.glob("*.jpg")) for d in
                    (args.clean_dir, args.noisy_dir))
    if not clean or clean != noisy:
        raise ValueError("Expected matching nonempty A JPEG folders")
    if not args.allow_subset and (len(clean) != 31500 or "00156.jpg" not in clean):
        raise ValueError("Expected 31,500 pairs including 00156.jpg. Use --allow-subset for tests.")
    return clean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--nwpu", type=Path)
    source.add_argument("--dataport", type=Path, help="Official training ZIP, DOI 10.21227/asth-ra98")
    source.add_argument("--paired", type=Path, help="Parent of Clean_A and Noisy_A")
    source.add_argument("--clean-dir", type=Path)
    parser.add_argument("--noisy-dir", type=Path, help="Required with --clean-dir")
    parser.add_argument("--allow-subset", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise", choices=["normal", "uniform"], default="normal")
    parser.add_argument("--variances", type=float, nargs="+",
                        default=[i/10 for i in range(10)])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Build a prefix for smoke tests")
    args = parser.parse_args()
    if bool(args.clean_dir) != bool(args.noisy_dir):
        parser.error("Use --clean-dir together with --noisy-dir")
    if args.workers < 1 or args.seed < 0 or (args.limit is not None and args.limit < 1):
        parser.error("Need positive workers/limit and a nonnegative seed")
    if not all(v >= 0 and np.isfinite(v) for v in args.variances):
        parser.error("Variances must be finite and nonnegative")
    names = list_inputs(args)[:args.limit]
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    for file in ("A.npy", "B.npy", "manifest.json"):
        if (out / file).exists():
            raise FileExistsError(out / file)
    shape = (len(names), 2, 256, 256)
    a, b = (np.lib.format.open_memmap(out / filename, "w+", dtype=np.uint8, shape=shape)
            for filename in ("A.npy", "B.npy"))
    rows = []
    with mp.Pool(args.workers, initializer=setup, initargs=(args,)) as pool:
        for row, a_sample, b_sample in pool.imap(build, enumerate(names), chunksize=4):
            index = row["row"]
            a[index], b[index] = a_sample, b_sample
            rows.append(row)
            if len(rows) % 1000 == 0 or len(rows) == len(names):
                print(f"Built {len(rows)}/{len(names)} pairs", flush=True)
    a.flush()
    b.flush()
    del a, b
    manifest = dict(
        mode="dataport" if args.dataport else "reconstructed_proxy" if args.nwpu else "imported_pairs",
        fixture_verified=any(r.get("public_fixture_verified") for r in rows),
        args=report_args(args),
        shape=shape, dtype="uint8", channels=["noisy", "clean"], units="linear 0..255",
        split="training candidates only, no test TIFF included",
        source_zip_sha256=digest(args.nwpu or args.dataport) if args.nwpu or args.dataport else None,
        generator_sha256=digest(Path(__file__)),
        versions=dict(numpy=np.__version__, pillow=PIL.__version__),
        references=["https://doi.org/10.21227/asth-ra98", "https://arxiv.org/pdf/2004.11021",
                    "https://github.com/YuFan-Cai/SNet-X/tree/main/Data/Train"],
        source_A=("NWPU-RESISC45 sorted path, Pillow L, mean-one independent multiplicative "
                  "gain per pixel before clipping and rounding, both JPG Q75. Per-source PCG64 "
                  "seed=[seed,row]. Equal contiguous variance bins by within-class index. "
                  "The defaults approximate ten observed bins. Synthetic noise draws differ from DataPort."
                  if args.nwpu else "Provided grayscale JPG pairs. Only fixture 00156 can be verified."),
        source_B="Decoded A, x2 bicubic a=-0.75 noisy / nearest clean, bottom right, JPG Q95.",
        sha256={f: digest(out / f) for f in ("A.npy", "B.npy")}, samples=rows)
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    print(manifest["mode"], manifest["shape"], manifest["sha256"], flush=True)


if __name__ == "__main__":
    main()
