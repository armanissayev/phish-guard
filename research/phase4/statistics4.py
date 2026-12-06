"""Design-conditional summaries for the locked model pair."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from frozen import HERE
from common import read_json
from data import parse
from inventory import token

SPEC = read_json(HERE/'sampling.json')


def hash_order(value):
    return token(json.dumps([SPEC['seed'], value], separators=(',', ':'), ensure_ascii=False))


def ratio(a,b):
    return float(a/b) if b else None


def metrics(y,score,decision,weights=None):
    y = np.asarray(y,dtype=int)
    s = np.asarray(score,dtype=float)
    a = np.asarray(decision,dtype=bool)
    w = np.ones(len(y)) if weights is None else np.asarray(weights,dtype=float)
    if (not len(y) or not (y.shape==s.shape==a.shape==w.shape) or not np.isin(y,[0,1]).all()
            or not np.isfinite(w).all() or (w<=0).any() or not np.isfinite(s).all() or ((s<0)|(s>1)).any()):
        raise ValueError('Invalid metric inputs')
    tn,fp,fn,tp = np.bincount(2*y+a,weights=w,minlength=4)
    raw = np.bincount(2*y+a,minlength=4)
    clip = np.clip(s,1e-7,1-1e-7)
    bins = np.minimum((s*10).astype(int),9)
    calibration = []
    for i in np.unique(bins):
        m = bins==i
        calibration.append(dict(bin=int(i),rows=int(m.sum()),positive_rows=int(y[m].sum()),mass=float(w[m].sum()),
                                mean_probability=float(np.average(s[m],weights=w[m])),
                                observed=float(np.average(y[m],weights=w[m]))))
    return dict(rows=len(y),raw_counts=dict(zip(('tn','fp','fn','tp'),map(int,raw))),
        weighted_counts=dict(tn=tn,fp=fp,fn=fn,tp=tp),recall=ratio(tp,tp+fn),fpr=ratio(fp,fp+tn),
        fnr=ratio(fn,tp+fn),specificity=ratio(tn,tn+fp),precision=ratio(tp,tp+fp),f1=ratio(2*tp,2*tp+fp+fn),
        ap=float(average_precision_score(y,s,sample_weight=w)) if tp+fn else None,
        roc_auc=float(roc_auc_score(y,s,sample_weight=w)) if len(set(y))==2 else None,
        brier=float(np.average((s-y)**2,weights=w)),log_loss=float(-np.average(y*np.log(clip)+(1-y)*np.log1p(-clip),weights=w)),
        ece=sum(b['mass']*abs(b['mean_probability']-b['observed']) for b in calibration)/w.sum(),bins=calibration)


def paired_rates(domain,y,native,candidate,draws=10000,seed=42):
    """Exact empirical cluster bootstrap compressed by identical domain sums."""
    y=np.asarray(y,int)
    a,b=np.asarray(native,bool),np.asarray(candidate,bool)
    totals=pd.DataFrame(dict(domain=np.asarray(domain),p=y,n=1-y,atp=a*y,afp=a*(1-y),btp=b*y,bfp=b*(1-y))).groupby('domain').sum()
    patterns,counts=np.unique(totals.to_numpy(dtype=int),axis=0,return_counts=True)
    rng=np.random.default_rng(seed)
    blocks=[]
    for j in range(0,draws,128):
        masses=rng.multinomial(len(totals),counts/counts.sum(),size=min(128,draws-j))
        p,n,atp,afp,btp,bfp=(masses@patterns).T
        with np.errstate(divide='ignore',invalid='ignore'):
            blocks.append(np.column_stack((atp/p,afp/n,btp/p,bfp/n,(btp-atp)/p,(bfp-afp)/n)))
    return np.vstack(blocks)


def interval(values):
    finite=np.asarray(values)[np.isfinite(values)]
    return dict(bounds=np.quantile(finite,[.025,.975]).tolist() if len(finite) else [None,None],valid=len(finite))


def impact(prevalence,recall,fpr):
    if recall is None or fpr is None:
        return None
    positives=100000*prevalence
    negatives=100000-positives
    tp,fp=positives*recall,negatives*fpr
    return dict(tp=tp,fn=positives-tp,fp=fp,tn=negatives-fp,alerts=tp+fp,precision=ratio(tp,tp+fp),
                false_alerts_per_detection=ratio(fp,tp))


def groups(frame):
    yield 'all',np.ones(len(frame),bool)
    parts=[parse(u) for u in frame.url]
    home=np.array([p.path in ('','/') and not p.query for p,_ in parts])
    deep=np.array([len([s for s in p.path.split('/') if s])>=2 for p,_ in parts])
    for scheme in ('http','https'):
        m=(frame.scheme==scheme).to_numpy()
        yield scheme,m
        for shape,subset in [('home',home),('deep',deep),('other',~home&~deep)]:
            yield scheme+'_'+shape,m&subset
    length=frame.url.str.len()
    for name,mask in [('length_le50',length<=50),('length_51_100',length.between(51,100)),('length_gt100',length>100)]:
        yield name,np.asarray(mask)
    for name,mask in [('query',[bool(p.query) for p,_ in parts]),('host_3plus_labels',[len(h.split('.'))>=3 for _,h in parts]),
                      ('auth_terms',frame.url.str.contains('login|verify|auth|account|password',case=False))]:
        yield name,np.asarray(mask)
        yield 'without_'+name,~np.asarray(mask)
    for field,values in [('source',frame.source),('utc_month',frame.utc_month)]:
        for value in sorted(values.unique()):
            yield field+'/'+value,(values==value).to_numpy()


def targets(groups):
    def status(point,bounds,limit,upper):
        if point is None: return dict(point_met=None,interval_support='undefined')
        met=point<=limit if upper else point>=limit
        lo,hi=bounds
        support='inconclusive'
        if lo is not None:
            if (hi<=limit if upper else lo>=limit): support='supports attainment'
            elif (lo>limit if upper else hi<limit): support='supports failure'
        return dict(estimate=point,bounds=bounds,limit=limit,point_met=met,interval_support=support)
    all_rows=groups['all']
    gates={}
    for endpoint,key,rate,limit,upper in [('overall_fpr','all','fpr',.05,True),('recall','all','recall',.70,False),
                ('http_fpr','http','fpr',.10,True),('https_deterioration','https','delta_fpr',.02,True)]:
        g=groups[key]
        point=g['candidate'][rate] if rate!='delta_fpr' else g[rate]
        ci=g['intervals'][rate if rate=='delta_fpr' else 'candidate_'+rate]['bounds']
        gates[endpoint]=status(point,ci,limit,upper)
    bounds=all_rows['intervals']['delta_recall']['bounds']
    ni=bounds[0] is not None and bounds[0]>-.02
    gates['recall_noninferior']=dict(bounds=bounds,margin=-.02,lower_bound_passes=ni)
    return dict(gates=gates,joint_pass=ni and all(gates[k]['point_met'] for k in list(gates)[:4]),
                fpr_superiority=all_rows['intervals']['delta_fpr']['bounds'][1] is not None and all_rows['intervals']['delta_fpr']['bounds'][1]<0)


def compare(frame,prob,native_score,native_dec,cutoff,primary=True):
    rows,scenarios={},[]
    decision=prob>=cutoff
    for group,m in groups(frame):
        if not m.any() or (not primary and group not in ('all','http','https')): continue
        sub=frame.loc[m]
        y=sub.y.to_numpy()
        a=metrics(y,native_score[m],native_dec[m],sub.sampling_weight)
        b=metrics(y,prob[m],decision[m],sub.sampling_weight)
        row=dict(domains=int(sub.domain.nunique()),positive_domains=int(sub.domain[y==1].nunique()),
                 negative_domains=int(sub.domain[y==0].nunique()),ensemble=a,candidate=b,
                 disagreements=int((native_dec[m]!=decision[m]).sum()),denominator=len(y))
        for endpoint in ('recall','fpr'):
            row['delta_'+endpoint]=None if a[endpoint] is None else b[endpoint]-a[endpoint]
        core=group in ('all','http','https')
        if core or max(row['positive_domains'],row['negative_domains'])>=25:
            draws=paired_rates(sub.domain,y,native_dec[m],decision[m])
            names=('ensemble_recall','ensemble_fpr','candidate_recall','candidate_fpr','delta_recall','delta_fpr')
            row['intervals']={name:interval(draws[:,k]) for k,name in enumerate(names)
                              if core or row['positive_domains' if name.endswith('recall') else 'negative_domains']>=25}
            if group=='all' and primary:
                for model,point,offset in [('ensemble',a,0),('candidate',b,2)]:
                    for p in SPEC['prevalences']:
                        estimate=impact(p,point['recall'],point['fpr'])
                        sims=[impact(p,r,f) for r,f in draws[:,offset:offset+2] if np.isfinite([r,f]).all()]
                        scenarios.append(dict(model=model,prevalence=p,per_100000=estimate,intervals={
                            key:interval([v[key] for v in sims if v[key] is not None]) for key in estimate}))
        rows[group]=row
    return dict(groups=rows,scenarios=scenarios)
