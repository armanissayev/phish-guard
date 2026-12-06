"""Run both regression suites and independently check the frozen development evidence."""
import re
import subprocess
import sys
import numpy as np
import pandas as pd
from data import HERE,digest,pool,read_json,write_json,check_split,feature_arrays,matrix,checksum
from external import check_freeze,dev_frame,load_xgb
from operating import apply,mappings,thresholds
from common import ROOT

def suite(folder):
    result=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s',str(folder),'-v'],
                          text=True,capture_output=True)
    if result.returncode or 'skipped=' in result.stderr:raise RuntimeError(result.stderr)
    return int(re.search(r'Ran (\d+) tests?',result.stderr)[1])

def verify(out):
    historical=suite(HERE.parent/'tests');current=suite(HERE/'tests')
    backend=subprocess.run([sys.executable,'-B',str(ROOT/'backend/test_predict.py')],capture_output=True,text=True,check=True)
    assert 'Test completed successfully!' in backend.stdout
    f=read_json(out/'configs/freeze.json');check_freeze(out,f['seeds'])
    pooldf,ar=pool(out)
    recomputed=0
    for seed in f['seeds']:
        part=dict(np.load(out/'results'/f'partition-{seed}.npz'));check_split(pooldf,part)
        stored=pd.read_csv(out/'results'/f'splits-{seed}.csv').set_index('role')
        for role,ids in part.items():assert checksum(pooldf.key.iloc[ids])==stored.at[role,'ordered_keys_sha256']
        rules=read_json(out/'thresholds'/f'rules-{seed}.json')
        for name,r in rules.items():
            m=load_xgb(out/'artifacts'/f'{name}-{seed}.ubj')
            x=matrix(ar,r['rep']);cal=part['cal'];t=part['threshold']
            learned=mappings(pooldf.y.to_numpy()[cal],m.predict_proba(x[cal])[:,1].astype(float))
            method=r['chosen_calibration']
            assert learned==r['calibrators']
            s=apply(m.predict_proba(x[t])[:,1],method,learned[method])
            assert thresholds(pooldf.iloc[t],s)==r['cutoffs']
            recomputed+=len(r['cutoffs'])
    audit=pd.read_csv(out/'lodo/overlap.csv')
    assert len(audit)==4 and (audit.fit_test_domain_overlap==0).all()
    checked_models=0
    for file in [*(out/'artifacts').glob('*.json'),*(out/'lodo/selected_fits/artifacts').glob('*.json')]:
        assert read_json(file)['sha256']==digest(file.with_suffix('.ubj'))
        checked_models+=1
    records=pd.read_csv(out/'results/development.csv',float_precision='round_trip')
    name=f['model'];model=load_xgb(out/'artifacts'/f'{name}-42.ubj')
    r=read_json(out/'thresholds/rules-42.json')[name];method=r['chosen_calibration'];fields=['tn','fp','fn','tp']
    ex=set(pd.read_pickle(out/'work/domain_sources.pkl').index);checks=0
    for cohort in ('phresh','expanded11'):
        meta=dev_frame(cohort,ex,out.name=='smoke');arr=feature_arrays(meta.url)
        scores=apply(model.predict_proba(matrix(arr,r['rep']))[:,1],method,r['calibrators'][method])
        for rule in r['cutoffs']:
            step=scores>=rule['t']
            counts=np.bincount(2*meta.y.to_numpy()+step,minlength=4)
            g=records[(records.model==name)&(records.cohort==cohort)&(records.seed==42)&(records.group=='all')&
                      (records.policy==rule['policy'])&(records.budget==rule['budget'])]
            assert g.threshold.item()==rule['t'] and np.array_equal(g[fields].to_numpy()[0],counts)
            checks+=1
    if out.name!='smoke':
        assert digest(HERE.parent/'phase4/candidate.ubj')==read_json(out/'artifacts'/f'{name}-42.json')['sha256']
    write_json(out/'results/qa.json',dict(phase3_tests=current,historical_tests=historical,backend_prediction='passed',
        verified_model_files=checked_models,recomputed_validation_thresholds=recomputed,full_partitions_checked=len(f['seeds'])*5,lodo_folds=len(audit),
        independently_recomputed_primary_cohort_matrices=checks,immutable_freeze_valid=True))
