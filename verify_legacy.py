"""Run the original Mixer and compare with the optimized published predictions.

First export LegacyNet.py as described in Filter/SNet-X/benchmark.py, install
einops and run reproduce.py. This check requires enough device memory for
the entire patch-based inference graph on a 1024 x 1024 image.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / 'Filter/SNet-X'
sys.path.insert(0, str(MODEL))
from inference import EXAMPLES
from train import read_band
from virtual_metrics import score


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--published', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--legacy', type=Path, default=MODEL/'LegacyNet.py')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    src = args.legacy.read_bytes().replace(b'\r\n', b'\n')
    blob = hashlib.sha1(b'blob %d\0' % len(src) + src).hexdigest()
    if blob != '951e463b8c59e4a5efa8b6a8bbcbf86dca8a427c':
        raise ValueError('Export the original Net.py as described in Filter/SNet-X/benchmark.py.')
    spec = importlib.util.spec_from_file_location('LegacyNet', args.legacy)
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    prior = json.loads((args.published/'run.json').read_text(encoding='utf-8'))
    info = dict(legacy_blob=blob, torch=str(torch.__version__), device=args.device,
                optimized_tile=prior['tile'], scenes={})
    for tag, key in [('A','virtual-a'), ('B','virtual-b'), ('CP','cp-sar'), ('ERS','ers-1')]:
        path, v = EXAMPLES[key]
        checkpoint = MODEL/f'Weight/model_{v}.pth'
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if prior['checkpoints']['SNet-X_'+v] != digest:
            raise ValueError('Different published checkpoint')
        net = legacy.Mixer().to(args.device).eval()
        net.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
        x = torch.tensor(read_band(path), device=args.device, dtype=torch.float32)[None]
        estimate = net(x, key=False)[0].clamp_min(0).cpu().numpy()
        optimized = np.load(args.published/'predictions'/f'SNet-X_{tag}.npy', allow_pickle=False)
        if estimate.shape != optimized.shape or not np.isfinite(estimate).all() or not np.isfinite(optimized).all():
            raise ValueError(f'Invalid bands for {tag}')
        delta = estimate.astype(float) - optimized
        rel = float(np.linalg.norm(delta) / np.linalg.norm(estimate.astype(float)))
        row = dict(relative_l2=rel, max_absolute=float(np.abs(delta).max()), checkpoint=digest)
        if rel > 1e-5:
            raise ValueError(f'Check FP32 equivalence for {tag}: {rel}')
        if tag in ('A','B'):
            ref = read_band(path.with_name(f'Refer-{v}.tiff'))
            row['full'] = score(estimate, ref)
            row['optimized_full'] = score(optimized, ref)
            row['lower_half'] = score(estimate[len(ref)//2:], ref[len(ref)//2:])
            crop = net(x[:, :256, :256], key=False)[0].cpu().numpy()
            row['ul256_before_clamp'] = score(crop, ref[:256, :256])
        else:
            np.save(out/f'SNet-X_{tag}.npy', estimate, allow_pickle=False)
        print(tag, row, flush=True)
        info['scenes'][tag] = row
        del net
    (out/'comparison.json').write_text(json.dumps(info, indent=2, allow_nan=False), encoding='utf-8')
    if args.device.startswith('cuda'):
        torch.cuda.empty_cache()
    subprocess.run([sys.executable, '-B', str(ROOT/'Judgement-Real/replicate_real.py'),
                    '--predictions', str(out), '--output', str(out/'real.json'),
                    '--device', args.device, '--threads', '3', '--teacher', 'B'], check=True)


if __name__ == '__main__':
    main()
