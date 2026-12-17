"""Reproduce the four other IGARSS baselines on the public full-size rasters.

Run as a script. Requires numpy, scipy, tifffile (or rasterio), torch,
pytorch-wavelets for POAC, and MATLAB with the bundled Windows BM3D MEX
files for MuLoG-BM3D. Select a subset with --methods or --cases.
Lee is corrected by default. For historical comparisons use
--methods Lee-legacy POAC deSpeckNet MuLoG-BM3D.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'Data' / 'Test'
CASES = {
    'A': DATA / 'Virtual-SAR/Test-A.tiff',
    'B': DATA / 'Virtual-SAR/Test-B.tiff',
    'CP': DATA / 'CP-SAR/Test-RR.tiff',
    'ERS': DATA / 'ERS-1/Test-VV.tiff',
}
MULOG = 'MuLoG-BM3D'
METHODS = ('Lee', 'POAC', 'deSpeckNet', MULOG)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_image(path):
    try:
        from tifffile import imread
    except ImportError:
        import rasterio
        with rasterio.open(path) as src:
            return src.read(1)
    return imread(path)


def run_python(method, case, image, tile_size, threads, noise_cv):
    variant = 'A' if case == 'A' else 'B'
    if method in ('Lee', 'Lee-legacy', 'Lee-fixedCV'):
        import scipy
        from scipy.ndimage import uniform_filter
        from Lee.Lee import Lee
        window = 5 if variant == 'A' else 9
        if method != 'Lee-legacy':
            out = Lee(image, window, noise_cv).clip(min=0)
            return out, dict(window=window, scipy=scipy.__version__, noise_cv=noise_cv,
                             min_signal_variance=0, historical=False)
        # Reproduce the legacy implementation only when requested. Its within-window CV
        # cancels the signal term. Preserve its rounding on the published data.
        image = image.astype(np.float64, copy=False)
        mean = uniform_filter(image, window)
        variance = np.maximum(uniform_filter(image**2, window) - mean**2, 0.)
        safe = np.where(mean == 0, 1.e-7, mean)
        sigma = np.sqrt(variance) / safe
        signal = (variance + safe**2) / (sigma**2 + 1.) - mean**2
        total = mean**2 * sigma**2 + signal
        out = (mean + signal / np.where(total == 0, 1.e-7, total) * (image-safe)).clip(min=0)
        return out, dict(window=window, scipy=scipy.__version__, historical=True,
                         max_abs_vs_box=float(np.max(np.abs(out-mean))))

    import torch
    torch.set_num_threads(threads)
    with torch.inference_mode():
        x = torch.from_numpy(image).float()[None]
        if method == 'POAC':
            import pytorch_wavelets
            from POAC.POAC import wavelet_transform, poac, wavelet_inverse
            ll, lh, hl, hh = wavelet_transform(x)
            out = wavelet_inverse(ll, poac(ll, lh, hl, hh))[0, 0]
            config = dict(wavelet='db3', mode='symmetric', levels=1,
                          pytorch_wavelets=pytorch_wavelets.__version__)
        elif method == 'deSpeckNet':
            from deSpeckNet.train import deSpeckNet
            weights = HERE / 'deSpeckNet' / 'Weight' / ('model_' + variant + '.pth')
            model = deSpeckNet().eval()
            model.load_state_dict(torch.load(weights, map_location='cpu',
                                             weights_only=True), strict=True)
            # fcn_noise has no path to fcn_clean. Only evaluate fcn_clean.
            # 17 convolutions of size 3, dilation 1, zero-padded per layer.
            h, w = image.shape
            out = torch.empty((h, w), dtype=x.dtype)
            step = tile_size or max(h, w)
            for y in range(0, h, step):
                for u in range(0, w, step):
                    top, left = max(0, y - 17), max(0, u - 17)
                    tile = x[:, None, top:y+step+17, left:u+step+17]
                    clean = model.fcn_clean(tile)[0, 0]
                    dst = out[y:y+step, u:u+step]
                    a, b = y - top, u - left
                    dst.copy_(clean[a:a+dst.shape[0], b:b+dst.shape[1]])
            config = dict(variant=variant, weights_sha256=sha256(weights),
                          tile_size=tile_size, halo=17, branch='fcn_clean')
        else:
            raise ValueError(method)
        return out.clamp_min(0).numpy(), dict(config, torch=torch.__version__)


def save(output, method, case, array, config):
    if (array.shape != read_image(CASES[case]).shape or
            not np.isfinite(array).all() or np.iscomplexobj(array)):
        raise ValueError(f'Invalid output from {method} on {case}')
    path = output / f'{method}_{case}.npy'
    np.save(path, np.ascontiguousarray(array), allow_pickle=False)
    record = dict(method=method, case=case, parameters=config,
                  input_sha256=sha256(CASES[case]), output_sha256=sha256(path),
                  shape=list(array.shape), dtype=str(array.dtype), numpy=np.__version__)
    path.with_suffix('.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    print(path, config, flush=True)


def save_matlab(output, case, job):
    from scipy.io import loadmat
    data = loadmat(job / f'{case}.mat', squeeze_me=True)
    save(output, MULOG, case, data['out'], dict(
        L=1, T=6, K=10, parallel=False, denoiser='bm3d', matlab=str(data['release'])))


def run_matlab(output, cases, executable):
    with tempfile.TemporaryDirectory(prefix='mulog-', dir=str(output)) as tmp:
        folder = Path(tmp).resolve()
        prefs = folder / 'prefs'
        prefs.mkdir()
        jobs = [dict(name=case, input=str(CASES[case])) for case in cases]
        (folder / 'jobs.json').write_text(json.dumps(jobs), encoding='utf-8')
        root = (HERE / 'MuLoG').as_posix().replace("'", "''")
        job = folder.as_posix().replace("'", "''")
        command = [executable] + (['-wait'] if os.name == 'nt' else [])
        command.extend(['-batch', f"addpath('{root}'); paper_mulog('{job}')"])
        subprocess.run(command, env=dict(os.environ, MATLAB_PREFDIR=str(prefs)), check=True)
        for case in cases:
            save_matlab(output, case, folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--methods', nargs='+', choices=(*METHODS, 'Lee-legacy', 'Lee-fixedCV'),
                        default=METHODS)
    parser.add_argument('--cases', nargs='+', choices=CASES, default=list(CASES))
    parser.add_argument('--matlab', default='matlab')
    parser.add_argument('--tile-size', type=int, default=256, help='deSpeckNet only, 0 for whole image')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--noise-cv', type=float, default=.5227,
                        help='Noise coefficient of variation for the corrected Lee filter')
    args = parser.parse_args()
    if args.tile_size < 0 or args.threads < 1:
        parser.error('Expected nonnegative tile size and positive thread count')
    args.output.mkdir(parents=True, exist_ok=True)
    for method in args.methods:
        for case in args.cases:
            for suffix in ('.npy', '.json'):
                dest = args.output / (method + '_' + case + suffix)
                if dest.exists():
                    parser.error(f'{dest} exists. Use a new output directory.')
    for method in args.methods:
        if method == MULOG:
            run_matlab(args.output, args.cases, args.matlab)
            continue
        for case in args.cases:
            arr, config = run_python(method, case, read_image(CASES[case]),
                                     args.tile_size, args.threads, args.noise_cv)
            save(args.output, method, case, arr, config)


if __name__ == '__main__':
    main()
