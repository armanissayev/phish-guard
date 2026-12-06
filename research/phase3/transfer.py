"""Exploratory transfer check for the already selected recipe, after the freeze."""
import csv
from collections import Counter
import pandas as pd
from data import ROOT,SOURCES,matrix,pool,read_json,write_json
from experiments import fit_one
from source_context import source_fold
from external import check_freeze
from operating import apply,counts,mappings,thresholds
from operating import ranking

def transfer(out,seeds,smoke):
    lock=check_freeze(out,seeds);name=lock['model']
    # This follow-up evaluates the frozen full-run source-weighted recipe specifically.
    if smoke or name!='source':
        return
    root=out/'lodo/selected_fits';(root/'artifacts').mkdir(parents=True,exist_ok=True)
    d,arrays=pool(out);x=matrix(arrays,'invariant')
    report=[];receipts={}
    chosen=read_json(out/'thresholds/rules-42.json')[name]['chosen_calibration']
    for source in SOURCES:
        p,_,(sub,held_features),_,_=source_fold(d,arrays,source,False)
        fit,stop=p['fit'],p['stop'];m,info=fit_one(root,f'source-held-{source}','invariant',d.iloc[fit],d.iloc[stop],x[fit],x[stop],'source',False)
        a=p['cal'];t=p['threshold'];params=mappings(d.y.to_numpy()[a],m.predict_proba(x[a])[:,1])[chosen]
        def score(ids):return apply(m.predict_proba(x[ids])[:,1],chosen,params)
        cut=[r for r in thresholds(d.iloc[t],score(t)) if r['policy']==lock['policy']]
        receipts[str(source)]=dict(sha256=info['sha256'],calibration=chosen,parameters=params,cutoffs=cut)
        s=apply(m.predict_proba(matrix(held_features,'invariant'))[:,1],chosen,params)
        for rule in cut:
            report.append(dict(source=source,model=name,calibration=chosen,policy=rule['policy'],budget=rule['budget'],
                cutoff=rule['t'],**counts(sub,s,rule['t']),**ranking(sub.y.to_numpy(),s)))
    pd.DataFrame(report).to_csv(out/'lodo/selected_transfer.csv',index=False)
    write_json(root/'rules.json',receipts)
    source_rows=[]
    for s in SOURCES:
        path=ROOT/'backend/data'/f'dataset{s}.csv'
        with path.open(encoding='utf-8-sig',newline='') as f:
            c=Counter(row['type'] for row in csv.DictReader(f))
        source_rows.append(dict(source=s,raw_rows=sum(c.values()),raw_phishing=c['phishing'],raw_benign=c['legitimate']))
    pd.DataFrame(source_rows).to_csv(out/'source_bias/raw_source_counts.csv',index=False)
