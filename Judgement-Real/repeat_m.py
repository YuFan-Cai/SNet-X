"""Compare Table 3 to repeated ten-permutation measurements for all five methods.

Use --inputs for the baseline arrays and --snet for the SNet-X predictions.
Supply the MATLAB CSV from run_M on the *same* predictions. Both .npy and
.tif are supported for SNet-X. The code checks the deterministic terms.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import csv
from hashlib import sha256
import json
import sys
import numpy as np


def audit(task):
    repo, folder, snet, scene, method, groups, seed, reference = task
    sys.path.insert(0, str(repo/'Judgement-Real'))
    from replicate_real import m_index, read, SCENES, PAPER
    d, pol = SCENES[scene]
    raw = repo/'Data/Test'/d/f'Test-{pol}.tiff'
    base = snet if method == 'SNet-X' else folder
    path = base / f'{method}_{scene}.npy'
    if method == 'SNet-X' and not path.is_file():
        path = path.with_suffix('.tif')
    array = read(path)
    x = read(raw)
    if array.shape!=x.shape or x.shape!=(512,1536):
        raise ValueError('Unexpected input shape')
    r = m_index(x,array,seed,groups*10)
    for k in ('H','residual'):
        if abs(float(reference[k])-r[k]) > 1e-11:
            raise ValueError(f'Mismatch with MATLAB: {method} {scene} {k}')
    hp = np.asarray(r['H_shuffles']).reshape(groups,10).mean(axis=1)
    scores = 0.5*r['residual']+5000*np.abs(r['H']-hp)/hp
    # The corrected Lee filter has no matching Table 3 target.
    paper = PAPER[method][0 if scene=='CP' else 1] if method in PAPER else None
    matlab = float(reference['M'])
    lo,hi = np.quantile(scores,[.025,.975])
    result = dict(scene=scene,method=method,paper=paper,matlab=matlab,
                  matlab_match_2dp=None if paper is None else round(matlab,2)==paper,
                  minimum=float(scores.min()),maximum=float(scores.max()),
                  mean=float(scores.mean()),sd=float(scores.std(ddof=1)),q025=float(lo),q975=float(hi),
                  inside_observed=None if paper is None else bool(scores.min() <= paper <= scores.max()),
                  inside_central95=None if paper is None else bool(lo <= paper <= hi),
                  hits_2dp=None if paper is None else sum(round(float(v),2)==paper for v in scores),
                  M_at_expected_H=r['M_at_expected_H'],H=r['H'],residual=r['residual'],
                  blocks=r['blocks'],sha256=sha256(path.read_bytes()).hexdigest(),
                  input_sha256=sha256(raw.read_bytes()).hexdigest(),
                  sequence=scores.tolist(),H_shuffles=r['H_shuffles'])
    print(scene,method,paper,result['minimum'],result['maximum'],result['hits_2dp'],flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--snet',type=Path,help='Default: same directory as --inputs')
    for k in ('inputs','matlab','output'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--groups',type=int,default=50)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args()
    if min(args.workers,args.groups)<1 or args.groups<2:
        p.error('Need at least two groups and one worker')
    with args.matlab.open(encoding='utf-8-sig',newline='') as f:
        refs={r['file']:r for r in csv.DictReader(f)}
    methods=['Lee','POAC','MuLoG-BM3D','deSpeckNet','SNet-X']
    for scene in ('CP','ERS'):
        if f'Lee_{scene}.mat' not in refs:
            p.error(f'Missing Lee_{scene}.mat in MATLAB CSV. Run run_M on the matching MAT files.')
    tasks=[(args.repo,args.inputs,args.snet or args.inputs,scene,method,args.groups,args.seed,refs[method+'_'+scene+'.mat'])
           for scene in ('CP','ERS') for method in methods]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(audit,tasks))
    totals={}
    for scene in ('CP','ERS'):
        filtered=[r for r in rows if r['scene']==scene]
        values=np.asarray([r['sequence'] for r in filtered])
        winners=values.argmin(axis=0)
        totals[scene]=dict(wins={k:int((winners==i).sum()) for i,k in enumerate(methods)},
                           snet_lower_than_despecknet=int((values[-1]<values[-2]).sum()))
    output=dict(seed=args.seed,groups=args.groups,shuffles_per_group=10,numpy=np.__version__,
                rng='PCG64, reset once per method and scene, shared sequence across methods',
                rankings=totals,rows=rows)
    args.output.mkdir(exist_ok=False,parents=True)
    (args.output/'all_m.json').write_text(json.dumps(output,indent=2,allow_nan=False),encoding='utf8')
    with (args.output/'all_m.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=[k for k in rows[0] if k not in ('sequence','H_shuffles')],
                              extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    print(totals,flush=True)


if __name__=='__main__':
    main()
