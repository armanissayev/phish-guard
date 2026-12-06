"""Post-freeze comparisons. No outputs are consumed by fitting or selection."""
from collections import Counter
import numpy as np
import pandas as pd
from source_context import raw_source_domains
from data import HERE,EXTENDED,SOURCES,matrix,pool,read_json,take
from external import check_freeze,dev_frame,load_xgb
from operating import apply,counts,environments
from common import COHORTS
from models import ranking

def supplement(out,seeds,smoke):
    lock=check_freeze(out,seeds);d,ar=pool(out);src=HERE.parent
    select=[];mix=[];chars=[];quality=[];migration=[];thresholdenv=[]
    for source in SOURCES:
        for label in [0,1]:
            idx=take(np.flatnonzero(((d['mask'].to_numpy() & (1<<(source-1)))!=0)&(d.y.to_numpy()==label)),30000,42)
            if not len(idx):continue
            letters=Counter(''.join(d.url.iloc[idx]).lower());total=sum(letters.values())
            for char in './:-_?=%&#@0123456789abcdefghijklmnopqrstuvwxyz':
                chars.append(dict(source=source,y=label,character=char,frequency=letters[char]/total,rows=len(idx)))
    for seed in seeds:
        rules=read_json(out/'thresholds'/f'rules-{seed}.json');parts=np.load(out/'results'/f'partition-{seed}.npz')
        for name,r in rules.items():
            model=load_xgb(out/'artifacts'/f'{name}-{seed}.ubj');method=r['chosen_calibration']
            for role in ['select','threshold']:
                ids=parts[role];part=d.iloc[ids]
                s=apply(model.predict_proba(matrix(ar,r['rep'])[ids])[:,1],method,r['calibrators'][method])
                for env,mask in environments(part):
                    if not mask.any():continue
                    subset=part[mask];v=s[mask]
                    for policy in r['cutoffs']:
                        if policy['budget']!=.05 and role=='select':continue
                        metrics=counts(subset,v,policy['t'])
                        row=dict(model=name,seed=seed,role=role,env=env,policy=policy['policy'],budget=policy['budget'],
                            cutoff=policy['t'],negative_domains=subset.domain[subset.y==0].nunique(),**metrics)
                        (select if role=='select' else thresholdenv).append(row)
    env=pd.DataFrame(select)
    for seed in seeds:
        r=env[(env.seed==seed)&(env.model==lock['model'])&(env.policy==lock['policy'])]
        r=r[r.env.str.startswith('source')]
        for mi in np.linspace(0,1,6):
            a=r[r.env=='source1'].iloc[0];b=r[r.env=='source4'].iloc[0]
            mix.append(dict(seed=seed,share_source1=mi,share_source4=1-mi,fpr=a.fpr*mi+b.fpr*(1-mi),recall=a.recall*mi+b.recall*(1-mi)))
    if not smoke:
        from data import feature_arrays,digest
        excluded=raw_source_domains()
        for c in COHORTS:
            dev=dev_frame(c,excluded,False)
            a=feature_arrays(dev.url)[0]
            for name in 'ABCDE':
                file=out/'artifacts'/f'migration-{name}.ubj';info=read_json(file.with_suffix('.json'));m=load_xgb(file)
                x=pd.DataFrame(a,columns=EXTENDED)[info['columns']]
                s=m.predict_proba(x)[:,1]
                for budget,cut in info['thresholds'].items():
                    migration.append(dict(model=name,cohort=c,budget=float(budget),cutoff=cut,**counts(dev,s,cut),**ranking(dev.y.to_numpy(),s)))
            if c!='expanded11':continue
            # In selected crawl data a recorded 200 HTML response is stronger evidence of content than a redirect.
            path=src/'inputs/expanded/benign-11.csv'
            if digest(path)!=read_json(src/'configs/historical_sources.json')['files']['expanded/benign-11.csv']:raise ValueError('Crawl export changed')
            captures=pd.read_csv(path).set_index('url')
            r=read_json(out/'thresholds/rules-42.json')[lock['model']];model=load_xgb(out/'artifacts'/f"{lock['model']}-42.ubj")
            subset=dev[dev.y==0];scores=model.predict_proba(feature_arrays(subset.url)[1])[:,1] if r['rep']=='invariant' else model.predict_proba(matrix(feature_arrays(subset.url),r['rep']))[:,1]
            scores=apply(scores,r['chosen_calibration'],r['calibrators'][r['chosen_calibration']])
            cut=next(v['t'] for v in r['cutoffs'] if v['policy']==lock['policy'] and v['budget']==.05)
            for label,mask in [('recorded HTML 200',subset.url.map(captures.event).eq('page') & subset.url.map(captures.status).eq(200)),
                               ('recorded redirect',subset.url.map(captures.event).eq('redirect'))]:
                if mask.any():quality.append(dict(evidence=label,**counts(subset[mask],scores[mask],cut)))
    for filename,rows in [('results/selection_environments',select),('thresholds/constraint_reports',thresholdenv),
                          ('results/source_mixture',mix),('source_bias/character_frequencies',chars),
                          ('data_interventions/label_quality',quality),('results/migration_development',migration)]:
        pd.DataFrame(rows).to_csv(out/(filename+'.csv'),index=False)
