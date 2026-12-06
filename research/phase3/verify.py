"""Run both regression suites and independently check the frozen development evidence."""
import hashlib
import re
import subprocess
import sys
import numpy as np
import pandas as pd
from source_context import raw_source_domains, source_fold
from data import HERE,REPS,digest,pool,read_json,write_json,check_split,feature_arrays,matrix,checksum
from external import check_freeze,dev_frame,load_xgb
from operating import apply,mappings,thresholds
from common import ROOT, COHORTS

def suite(folder):
    result=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s',str(folder),'-v'],
                          text=True,capture_output=True)
    if result.returncode or 'skipped=' in result.stderr:raise RuntimeError(result.stderr)
    return int(re.search(r'Ran (\d+) tests?',result.stderr)[1])

def verify_transfer(out, data, arrays):
    audits = pd.read_csv(out/'lodo/overlap.csv').set_index('source')
    metrics = pd.read_csv(out/'lodo/metrics.csv',float_precision='round_trip')
    metrics = metrics.query("design=='lodo' and cohort=='held_source' and group=='all'")
    selected_path = out/'lodo/selected_transfer.csv'
    selected = pd.read_csv(selected_path,float_precision='round_trip') if selected_path.exists() else None
    count = 0
    for source in range(1,5):
        _, _, (held, features), _, audit = source_fold(data, arrays, source, out.name=='smoke')
        for key, value in audit.items():
            if key != 'source' and audits.loc[source,key] != value:
                raise ValueError(f'Source {source} audit mismatch: {key}')
        def check(decisions, row):
            actual = np.bincount(2*held.y.to_numpy()+decisions,minlength=4)
            if not np.array_equal(actual,[row.tn,row.fp,row.fn,row.tp]):
                raise ValueError(f'Source {source} confusion matrix mismatch')
        for name, rep in REPS.items():
            m = load_xgb(out/'lodo/corrected_fits/artifacts'/f'lodo{source}-{name}.ubj')
            scores = m.predict_proba(matrix(features,rep))[:,1]
            rows = metrics[(metrics.source==source)&(metrics.model==name)]
            assert len(rows)==3
            for row in rows.itertuples():
                check(scores>=row.cutoff,row)
                count += 1
        if selected is not None:
            root = out/'lodo/selected_fits'
            receipt = read_json(root/'rules.json')[str(source)]
            model = load_xgb(root/'artifacts'/f'source-held-{source}.ubj')
            scores = apply(model.predict_proba(matrix(features,'invariant'))[:,1],
                           receipt['calibration'],receipt['parameters'])
            rows = selected[selected.source==source].set_index('budget')
            for rule in receipt['cutoffs']:
                row = rows.loc[rule['budget']]
                assert row.cutoff == rule['t']
                check(scores>=rule['t'],row)
                count += 1
    return count


def verify(out):
    historical=suite(HERE.parent/'tests');current=suite(HERE/'tests')
    backend=subprocess.run([sys.executable,'-B',str(ROOT/'backend/test_predict.py')],capture_output=True,text=True,check=True)
    assert 'Test completed successfully!' in backend.stdout
    f=read_json(out/'configs/freeze.json');check_freeze(out,f['seeds'])
    pooldf,ar=pool(out)
    smoke_checks = {}
    if out.name == 'smoke':
        from data import SOURCES
        from source_context import pinned_source
        from smoke_data import global_conflicts
        conflicts = global_conflicts(pinned_source(source) for source in SOURCES)
        overlap = int(pooldf.key.isin(conflicts).sum())
        if (overlap or checksum(sorted(conflicts)) != f['population']['global_conflict_keys_sha256']
                or len(conflicts) != f['population']['global_conflicts']):
            raise ValueError('Smoke pool failed the global label conflict audit')
        smoke_checks = dict(global_conflicts_checked=len(conflicts), retained_global_conflicts=overlap)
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
    transfer_checks = verify_transfer(out, pooldf, ar)
    checked_models=0
    for file in [*(out/'artifacts').glob('*.json'),*(out/'lodo/selected_fits/artifacts').glob('*.json'),*(out/'lodo/corrected_fits/artifacts').glob('*.json')]:
        assert read_json(file)['sha256']==digest(file.with_suffix('.ubj'))
        checked_models+=1
    records=pd.read_csv(out/'results/development.csv',float_precision='round_trip')
    name=f['model'];model=load_xgb(out/'artifacts'/f'{name}-42.ubj')
    r=read_json(out/'thresholds/rules-42.json')[name];method=r['chosen_calibration'];fields=['tn','fp','fn','tp']
    ex=raw_source_domains();checks=0
    mined = set(pd.read_csv(out/'data_interventions/mined_membership.csv').domain_sha256)
    if any(hashlib.sha256(s.encode()).hexdigest() in mined for s in ex):
        raise ValueError('Mining pool overlaps the complete source-domain inventory')
    cohorts = pd.read_csv(out/'results/development_membership.csv').set_index('cohort')
    for cohort in COHORTS:
        meta=dev_frame(cohort,ex,out.name=='smoke')
        if checksum(meta.key) != cohorts.at[cohort,'keys_sha256']:
            raise ValueError(f'Changed external membership: {cohort}')
        if cohort not in ('phresh','expanded11'):
            continue
        arr=feature_arrays(meta.url)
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
        verified_model_files=checked_models,recomputed_validation_thresholds=recomputed,full_partitions_checked=len(f['seeds'])*5,lodo_folds=4,
        raw_source_domains=len(ex),recomputed_held_source_matrices=transfer_checks,
        independently_recomputed_primary_cohort_matrices=checks,immutable_freeze_valid=True,**smoke_checks))
