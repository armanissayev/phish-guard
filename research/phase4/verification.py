"""Independently compare Git objects and build the offline Phase 4 release manifest."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import subprocess

from scipy.stats import norm
import pandas as pd

from frozen import HERE, ROOT, registration, verify_files
from common import digest, read_json, write_json

P3=HERE.parent/'phase3'
FREEZE='387e50df275c272d3fc9d60e794a65365cafbc8f'
BASE='faa5c095eb2c4f9b32518d96adcffcba9c66d758'


def git(*args):
    return subprocess.check_output(['git','-C',str(ROOT),*args])


def same(path,ref):
    expected=git('show',ref+':'+path.relative_to(ROOT).as_posix())
    if path.read_bytes()!=expected:
        raise ValueError(f'Immutable artifact changed at {ref}: {path.name}')
    return digest(path)


def manifest():
    original=read_json(P3/'configs/freeze.json')
    checked={str(p):same(P3/p,FREEZE) for p in original['files']}
    if checked!=original['files']: raise ValueError('Registered hash mismatch')
    frozen=[P3/'configs/freeze.json',P3/'EXPERIMENTAL_PROTOCOL.md',P3/'data.py',P3/'thresholds/selection_history.csv',
            HERE/'candidate.json',HERE/'candidate.ubj',*(P3/'results'/f'partition-{s}.npz' for s in original['seeds'])]
    for path in frozen: same(path,FREEZE)
    old_files=read_json(HERE.parent/'configs/historical_sources.json')
    production=sorted((ROOT/'backend/models').glob('*.pkl'))
    for p in production:
        if same(p,'8f23b43')!=old_files['models'][p.name]: raise ValueError('Production model changed')
    for name in ['predict.py','features.py','server.py']:
        same(ROOT/'backend'/name,BASE)
    paths=[*frozen,*production,*(P3/p for p in checked),HERE/'EVALUATION_PROTOCOL.md',HERE/'evaluate.py',HERE/'power.json',
           HERE/'exclusions.json',HERE/'source_registry.json',HERE/'sampling.json',HERE/'PROTOCOL_AMENDMENTS.md',HERE/'requirements-lock.txt',
           HERE/'datasets/exclusion_registry.json',ROOT/'backend/requirements.txt',HERE.parent/'requirements.txt',
           *(ROOT/'backend'/p for p in ['predict.py','server.py','features.py','training_data.py','candidate.py']),
           *(HERE.parent/p for p in ['common.py','models.py','evaluation.py','configs/historical_sources.json',
             'reproducibility/manifest.json','reproducibility/training_sources.json','reproducibility/snapshot.py','reproducibility/snapshot_manifest.json']),
           *(P3/p for p in ['source_context.py','operating.py','mining.py','results/population.json']),
           *(HERE/p for p in ['inventory.py','frozen.py','statistics4.py','handoff.py','custody.py','run_validation.py','verification.py'])]
    pins=dict(sorted((p.relative_to(ROOT).as_posix(),digest(p)) for p in paths))
    config=registration.verify()
    chronology=[]
    for revision in ['37b25a8',FREEZE,'bceb19a','23ba197',BASE,'9d93698']:
        ref,stamp,subject=git('show','-s','--format=%H%n%cI%n%s',revision).decode().strip().split('\n')
        chronology.append(dict(revision=ref,committed_at=stamp,subject=subject))
    for a,b in zip(chronology,chronology[1:]):
        git('merge-base','--is-ancestor',a['revision'],b['revision'])
    deps=dict(line.split('==',1) for line in (HERE/'requirements-lock.txt').read_text().splitlines() if line)
    return dict(freeze_revision=FREEZE,study_baseline=BASE,chronology=chronology,registered_files_verified=len(checked),
        python=platform.python_version(),dependencies=deps,sha256=pins,
        primary=dict(candidate=config,ensemble=dict(models={p.name:digest(p) for p in production},phishing_class=0,
            rule='highest component confidence in its own predicted class; ties use XGBoost, SVM, logistic regression',
            fit_membership='unknown')),secondary={'candidate_T1_budgets':[.01,.10]},
        sizes_bytes={p.name:p.stat().st_size for p in [*production,HERE/'candidate.ubj']})


def power_audit():
    z=norm.ppf(.975);za=norm.ppf(.8)
    designs=[('overall FPR',.05,.01,3228),('HTTP FPR',.10,.02,1038),('HTTPS FPR',.05,.01,2190),
             ('recall estimation',.7,.03,4710),('paired recall difference',.20,.03,4710),
             ('recall noninferiority',.20,.02,4710)]
    locked={r['endpoint']:r for r in read_json(HERE/'power.json')}
    rows=[]
    for endpoint,parameter,width,planned in designs:
        paired=endpoint.startswith(('paired','recall noninf'))
        n=(z+za)**2*parameter/width**2 if paired else z*z*parameter*(1-parameter)/width**2
        for effect in [1.2,1.5,2.0]:
            target=math.ceil(n*effect)
            if effect==1.2 and target!=locked[endpoint]['cluster_adjusted_rows']:
                raise ValueError('Power registration mismatch')
            rows.append(dict(endpoint=endpoint,design_effect=effect,parameter=parameter,margin_or_half_width=width,
                planned_rows=planned,required_rows=target,minimum_domains=math.ceil(target/2),effective_n=planned/effect,
                approximate_power=norm.cdf(width*math.sqrt(planned/effect/parameter)-z) if paired else None,
                approximate_half_width=None if paired else z*math.sqrt(parameter*(1-parameter)*effect/planned)))
    return pd.DataFrame(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--create',action='store_true')
    args=p.parse_args()
    path=HERE/'FROZEN_MODEL_MANIFEST.json'
    data=manifest()
    if args.create:
        with path.open('x') as f: json.dump(data,f,indent=2,allow_nan=False);f.write('\n')
    elif read_json(path)!=data:
        raise ValueError('Release manifest differs from verified configuration')
    verify_files(data)
    if args.create: power_audit().to_csv(HERE/'results/power_audit.csv',index=False)
    print('Verified',len(data['sha256']),'release files and',data['registered_files_verified'],'original registered hashes')
