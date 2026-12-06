"""Reconstruct or verify the registered evaluator bundle from the internal freeze."""
import argparse
import shutil
from pathlib import Path
from data import HERE, read_json, digest, write_json
from external import check_freeze

def package(out, destination):
    f=read_json(out/'configs/freeze.json');check_freeze(out,f['seeds'])
    model=f['model'];seed=f['primary_seed']
    rule=read_json(out/'thresholds'/f'rules-{seed}.json')[model]
    path=out/'artifacts'/f'{model}-{seed}.ubj'
    sha=digest(path)
    if sha!=rule['model_sha256']:raise ValueError('Binary differs from frozen model')
    spec=dict(status='Frozen research candidate pending independent evaluation',model=model,seed=seed,
        sha256=sha,representation=rule['rep'],feature_code_sha256=f['selection_features_sha256'],
        calibration=rule['chosen_calibration'],parameters=rule['calibrators'][rule['chosen_calibration']],
        policy=f['policy'],cutoffs=[r for r in rule['cutoffs'] if r['policy']==f['policy']],
        population=f['population'],fit=read_json(path.with_suffix('.json'))['run'],
        partitions=f'../phase3/results/partition-{seed}.npz')
    binary=destination/'candidate.ubj';manifest=destination/'candidate.json'
    if destination.exists() and (binary.exists() or manifest.exists()):
        if not (binary.is_file() and manifest.is_file() and digest(binary)==sha and read_json(manifest)==spec):
            raise ValueError('Existing evaluator bundle has a different freeze')
    else:
        destination.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,binary);write_json(manifest,spec)
    return sha

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verify-registered',action='store_true')
    args=p.parse_args()
    target=HERE.parent/'phase4' if args.verify_registered else HERE/'work/evaluator_bundle'
    if args.verify_registered and not (target/'candidate.json').is_file():p.error('Registered package missing')
    print(package(HERE,target))
