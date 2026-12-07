"""Re-score historical development observations and compare against archived decisions."""
import json
import platform
import resource
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from frozen import HERE, load, predict
from common import write_json
from data import checksum
from external import dev_frame, groups
from predict import predict_urls
from source_context import raw_source_domains
from reproducibility.snapshot import capture_records
from data import identity
from statistics4 import paired_rates, interval

def replay():
    start = time.perf_counter()
    base = HERE.parent/'phase3/results'
    stored = pd.read_csv(base/'development.csv', float_precision='round_trip')
    membership = pd.read_csv(base/'development_membership.csv').set_index('cohort')
    bundle = load()
    excluded = raw_source_domains()
    results, times, comparisons = [], [], []
    archived_ci=pd.read_csv(base/'paired_intervals.csv')
    for cohort in ('phresh','expanded11'):
        d = dev_frame(cohort, excluded, False)
        if checksum(d.key) != membership.loc[cohort,'keys_sha256']:
            raise ValueError('Development membership changed')
        chunks = []
        for i in range(0,len(d),512):
            chunk = d.url.iloc[i:i+512]
            prob, score, native, winners, timing = predict(chunk,bundle)
            api = predict_urls(chunk.tolist())
            if any((r['prediction']=='phishing')!=p or r['best_model']!=['XGBoost','SVM','Logistic Regression'][w]
                   for r,p,w in zip(api,native,winners,strict=True)):
                raise ValueError('Production verdict or winning model mismatch')
            chunks.append((prob,score,native))
            times.append(dict(cohort=cohort,rows=len(chunk),**timing))
        prob,score,native = map(np.concatenate,zip(*chunks))
        primary=next(r['t'] for r in bundle[0]['cutoffs'] if r['budget']==.05)
        draws=paired_rates(d.domain,d.y,native,prob>=primary)
        previous=archived_ci.query("cohort==@cohort and left=='ensemble/native' and right=='source/T1' and group=='all'").iloc[0]
        for endpoint,col in [('recall',4),('fpr',5)]:
            bounds=interval(draws[:,col])['bounds']
            if not np.allclose(bounds,[previous[endpoint+'_low'],previous[endpoint+'_high']],rtol=0,atol=1e-12):
                raise ValueError('Paired interval replay mismatch')
            comparisons.append(dict(cohort=cohort,endpoint=endpoint,lower=bounds[0],upper=bounds[1],draws=len(draws)))
        if cohort=='expanded11':
            domains=set(d.domain)
            pairs=[r for r in capture_records() if r['cohort']==cohort and identity(r['http'])[1] in domains]
            h,_,ha,_,_=predict([r['http'] for r in pairs],bundle)
            s,_,sa,_,_=predict([r['https'] for r in pairs],bundle)
            flips=dict(pairs=len(pairs),source=int(((h>=primary)!=(s>=primary)).sum()),ensemble=int((ha!=sa).sum()))
            stored_pairs=pd.read_csv(base.parent/'protocol_invariant/pairs.csv').query("kind=='crawl'")
            for name,policy in [('source','T1'),('ensemble','native')]:
                row=stored_pairs.query("model==@name and policy==@policy").iloc[0]
                if flips['pairs']!=row.n or flips[name]!=round(row.n*row.flip): raise ValueError('Pair replay mismatch')
        configs = [('ensemble','native',None,score,native)]
        configs.extend(('source','T1',r['budget'],prob,prob>=r['t']) for r in bundle[0]['cutoffs'])
        for name,policy,budget,values,decision in configs:
            ref = stored[(stored.cohort==cohort)&(stored.model==name)&(stored.seed==42)&(stored.policy==policy)]
            if budget is not None:
                ref = ref[ref.budget==budget]
            for group,mask in groups(d):
                if not mask.any():
                    continue
                y = d.y.to_numpy()[mask]
                counts = np.bincount(2*y+decision[mask], minlength=4)
                row = ref[ref.group==group].iloc[0]
                if not np.array_equal(counts,row[['tn','fp','fn','tp']].to_numpy()):
                    raise ValueError(f'Historical matrix mismatch: {cohort}/{name}/{group}')
                ap = average_precision_score(y,values[mask])
                auc = roc_auc_score(y,values[mask]) if len(set(y))==2 else None
                if not np.isclose(ap,row.ap) or (auc is not None and not np.isclose(auc,row.roc_auc)):
                    raise ValueError('Historical ranking mismatch')
                results.append(dict(cohort=cohort,model=name,policy=policy,budget=budget,group=group,
                    rows=len(y),domains=d[mask].domain.nunique(),tn=int(counts[0]),fp=int(counts[1]),
                    fn=int(counts[2]),tp=int(counts[3]),ap=ap,auc=auc,decision_sha256=checksum(decision[mask].astype(int))))
    pd.DataFrame(results).to_csv(HERE/'results/historical_replay.csv',index=False)
    pd.DataFrame(comparisons).to_csv(HERE/'results/historical_intervals.csv',index=False)
    timing = pd.DataFrame(times)
    summary = {}
    for model in ('ensemble','candidate'):
        extract = timing[model+'_extract_s'].sum()*1e6/timing.rows.sum()
        prediction = timing[model+'_predict_s'].sum()*1e6/timing.rows.sum()
        summary[model] = dict(extraction_us_per_row=extract,prediction_us_per_row=prediction,end_to_end_us_per_row=extract+prediction)
    write_json(HERE/'results/replay_log.json',dict(population='historical development only',matched_matrices=len(results),
        checked_native_api_rows=int(timing.rows.sum()),timed_rows=int(timing.rows.sum()),batch_size=512,
        seconds=time.perf_counter()-start,process_maxrss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        platform=platform.platform(),python=platform.python_version(),machine=platform.machine(),timing=summary,
        historical_observed_pair_flips=flips))
if __name__=='__main__':
    replay()
