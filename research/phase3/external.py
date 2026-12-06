"""Score only registered development cohorts after verifying the internal freeze."""
import hashlib
import time
from pathlib import Path
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from source_context import raw_source_domains
from data import (COLS,HERE,SOURCES,checksum,digest,feature_arrays,identity,matrix,parse,pool,read_json,take,write_json)
from common import COHORTS,EXTENDED,load_data
from diagnostics import distributions
from evaluation import bootstrap
from features import candidate_feature_frame,feature_frame
from models import legacy_predictions,original_models
from operating import ranking,apply,calibration_stats,counts
from reproducibility.snapshot import capture_records

def check_freeze(out,seeds):
    f=read_json(out/'configs/freeze.json')
    if out.name=='smoke' and f['population']!=read_json(out/'results/population.json'):
        raise ValueError('Smoke freeze belongs to a different population. Rebuild with all --smoke --seeds 42.')
    if f['seeds']!=seeds or f['selection_features_sha256']!=digest(HERE/'data.py') or f['protocol_sha256']!=digest(HERE/'EXPERIMENTAL_PROTOCOL.md'):
        raise ValueError('Freeze does not match the evaluation')
    for path,sha in f['files'].items():
        if digest(out/path)!=sha: raise ValueError('Changed frozen artifact metadata: '+path)
    return f

def dev_frame(name,excluded,smoke):
    if name not in COHORTS: raise ValueError('Unregistered development cohort')
    d,_=load_data(HERE.parent,name)
    from integrity import benchmark_identity
    benchmark_identity(name,d)
    d['key'],d['domain'],d['scheme']=zip(*(identity(u) for u in d.url))
    bad=d.groupby('key').y.transform('nunique')>1
    d=d.loc[~bad & ~d.domain.isin(excluded)].drop_duplicates('key')
    if smoke:d=d.iloc[take(np.arange(len(d)),700,42)]
    if set(d.domain)&excluded or d.key.duplicated().any(): raise ValueError('External isolation failure')
    return d

def groups(d):
    yield 'all',np.ones(len(d),bool)
    for sc in ('http','https','schemeless'):
        yield sc,d.scheme.to_numpy()==sc
    for shape in ('home','deep','other'):
        yield shape,d['shape'].to_numpy()==shape

def benchmark(fn,n):
    fn()
    samples=[]
    for _ in range(5):
        start=time.perf_counter_ns();fn();samples.append((time.perf_counter_ns()-start)/1000/n)
    return float(np.median(samples))

def load_xgb(path):
    if digest(path)!=read_json(path.with_suffix('.json'))['sha256']:raise ValueError('Model hash mismatch')
    m=XGBClassifier(n_jobs=3);m.load_model(path);return m

def predict_legacy(name,old,urls,arrays):
    if name=='ensemble':
        s,p,_=legacy_predictions(old,feature_frame(urls));return s['ensemble'],p['ensemble']
    frame=feature_frame(urls)
    m=old['XGBoost']
    return m.predict_proba(frame)[:,0],m.predict(frame)==0

def evaluate(out,seeds,smoke):
    f=check_freeze(out,seeds); p2=HERE.parent; primary=f['policy']; chosen=f['model']
    hist=read_json(p2/'ablation/thresholds-42.json'); old,_=original_models()
    dtrain,train_arrays=pool(out); ex=raw_source_domains()
    mined_path=out/'data_interventions/mined_membership.csv'
    mined_domains=set(pd.read_csv(mined_path).domain_sha256) if mined_path.exists() else set()
    metrics=[];cal=[];curves=[];intervals=[];latency=[];pairs=[];audit=[];drift=[];stress=[];prev_month={}
    def group_metrics(name,seed,c,method,policy,budget,t,s,d,decision=None):
        for group,m in groups(d):
            if not m.any():continue
            y=d.y.to_numpy()[m];v=s[m]
            m0=counts(d[m],v,t) if decision is None else counts(d[m],decision[m].astype(float),.5)
            ran=rank_cache.get((name,seed,group))
            if ran is None:
                ran=ranking(y,v);rank_cache[name,seed,group]=ran
            metrics.append(dict(model=name,seed=seed,cohort=c,group=group,calibration=method,policy=policy,budget=budget,
                threshold=t,overshoot=max(0.,m0['fpr']-budget) if np.isfinite(m0['fpr']) and budget else np.nan,**m0,**ran))

    for c in COHORTS:
        d=dev_frame(c,ex,smoke); dom=set(d.domain)
        if any(hashlib.sha256(x.encode()).hexdigest() in mined_domains for x in dom):raise ValueError('Mining domain in evaluation')
        if c.endswith('10'):prev_month[c[:-2]]=dom
        if c.endswith('11') and dom&prev_month[c[:-2]]:raise ValueError('Temporal overlap')
        audit.append(dict(cohort=c,n=len(d),domains=len(dom),overlap=0,keys_sha256=checksum(d.key)))
        ar=feature_arrays(d.url); rank_cache={}; pred={}; batch=d.iloc[:min(512,len(d))]; batch_ar=(ar[0][:len(batch)],ar[1][:len(batch)])
        if c=='expanded11':
            synth=d.iloc[take(np.arange(len(d)),1200,42)]
            tails=[u.split('://',1)[1] for u in synth.url if '://' in u]
            paired={'synthetic':(['http://'+u for u in tails],['https://'+u for u in tails])}
            obs=[r for r in capture_records() if r['cohort']==c and identity(r['http'])[1] in dom]
            paired['crawl']=([r['http'] for r in obs],[r['https'] for r in obs])
            pair_ar={k:(feature_arrays(h),feature_arrays(s)) for k,(h,s) in paired.items() if len(h)}
        for seed in seeds:
            rules=read_json(out/'thresholds'/f'rules-{seed}.json')
            for name,r in rules.items():
                rep=r['rep']; m=load_xgb(out/'artifacts'/f'{name}-{seed}.ubj')
                score=m.predict_proba(matrix(ar,rep))[:,1];method=r['chosen_calibration']
                mapped=apply(score,method,r['calibrators'][method])
                for rule in r['cutoffs']:
                    t=rule['t'];b=rule['budget'];policy=rule['policy']
                    group_metrics(name,seed,c,method,policy,b,t,mapped,d)
                    if b==.05 and seed==42: pred[(name,policy)]=mapped>=t
                if seed!=42:continue
                for cm,params in r['calibrators'].items():
                    v=apply(score,cm,params)
                    for group,mask in groups(d):
                        if group not in ('all','http','https') or not mask.any():continue
                        stat,bins=calibration_stats(d.y.to_numpy()[mask],v[mask])
                        cal.append(dict(model=name,cohort=c,group=group,method=cm,**stat))
                        if group=='all' and name==chosen:
                            curves.extend(dict(cohort=c,method=cm,bin=i,n=n,predicted=x,observed=y) for i,n,x,y in bins)
                if c=='expanded11':
                    def extract(urls):
                        if rep=='invariant':
                            from data import invariant
                            return np.asarray([invariant(u) for u in urls],dtype='float32')
                        return matrix((candidate_feature_frame(urls).to_numpy(),None),rep)
                    n=len(batch); params=r['calibrators'][method]
                    score_fn=lambda a:apply(m.predict_proba(a)[:,1],method,params)
                    latency.append(dict(model=name,extract_us=benchmark(lambda:extract(batch.url),n),
                        batch_us=benchmark(lambda:score_fn(matrix(batch_ar,rep)),n),
                        end_to_end_us=benchmark(lambda:score_fn(extract(batch.url)),n),batch=n,
                        bytes=(out/'artifacts'/f'{name}-42.ubj').stat().st_size))
                    cuts={q['policy']:q['t'] for q in r['cutoffs'] if q['budget']==.05}
                    for kind,(a,h) in pair_ar.items():
                        sa=score_fn(matrix(a,rep));sh=score_fn(matrix(h,rep))
                        for pol,t in cuts.items():
                            pairs.append(dict(model=name,policy=pol,kind=kind,n=len(sa),flip=np.mean((sa>=t)!=(sh>=t)),
                                mean_delta=np.mean(sh-sa),mean_abs_delta=np.abs(sh-sa).mean()))
        for name in ['ensemble','XGBoost',*['P2-'+k for k in 'ABCDE']]:
            if name.startswith('P2-'):
                k=name[-1];rep={'A':'original','B':'extended','C':'original','D':'extended','E':'no_flag'}[k]
                path=p2/'artifacts'/f'{k}-42.ubj';m=load_xgb(path)
                def raw(urls,arrays):return m.predict_proba(matrix(arrays,rep))[:,1]
                cut=hist[k]['0.05'];s=raw(d.url,ar);dec=s>=cut;policy='P2-T1';size=path.stat().st_size
                scalar=lambda urls,arrays:(raw(urls,arrays),raw(urls,arrays)>=cut)
            else:
                s,dec=predict_legacy(name,old,d.url,ar);cut=np.nan;policy='native'
                modeldir=p2.parent/'backend/models'
                size=(sum((modeldir/f'{k}_model.pkl').stat().st_size for k in ('xgboost','svm','logistic_regression')) if name=='ensemble' else (modeldir/'xgboost_model.pkl').stat().st_size)
                scalar=lambda urls,arrays:predict_legacy(name,old,urls,arrays)
            group_metrics(name,42,c,'raw',policy,.05 if name.startswith('P2-') else None,cut,s,d,dec)
            pred[name,policy]=dec
            if c=='expanded11':
                if name.startswith('P2-'):
                    extract=lambda:matrix((candidate_feature_frame(batch.url).to_numpy(),None),rep)
                    infer=lambda x:m.predict_proba(x)[:,1]
                else:
                    extract=lambda:feature_frame(batch.url)
                    infer=(lambda x:legacy_predictions(old,x)) if name=='ensemble' else (lambda x:old[name].predict_proba(x))
                bx=extract();n=len(batch)
                latency.append(dict(model=name,extract_us=benchmark(extract,n),batch_us=benchmark(lambda:infer(bx),n),
                                    end_to_end_us=benchmark(lambda:infer(extract()),n),batch=n,bytes=size))
                for kind,(ha,hb) in pair_ar.items():
                    hurl,surl=paired[kind];sa,da=scalar(hurl,ha);sb,db=scalar(surl,hb)
                    pairs.append(dict(model=name,policy=policy,kind=kind,n=len(sa),flip=np.mean(da!=db),mean_delta=np.mean(sb-sa),mean_abs_delta=np.abs(sb-sa).mean()))
        if c in ('phresh','expanded11'):
            ci_pairs=[(('ensemble','native'),(chosen,primary)),(('C','T1'),('F','T1')),(('F','T1'),(chosen,primary)),((chosen,'T1'),(chosen,primary))]
            for left,right in ci_pairs:
                for group in ('all','http','https'):
                    keep=np.ones(len(d),bool) if group=='all' else d.scheme.to_numpy()==group
                    if not keep.any():continue
                    a=pred[left][keep];b=pred[right][keep];sub=d[keep];target=sub.y.to_numpy()
                    ca=counts(sub,a,.5);cb=counts(sub,b,.5)
                    intervals.append(dict(cohort=c,group=group,left='/'.join(left),right='/'.join(right),n=len(sub),domains=sub.domain.nunique(),
                        negatives=ca['tn']+ca['fp'],positives=ca['tp']+ca['fn'],
                        **{k+'_delta':cb[k]-ca[k] for k in ('recall','fpr','precision')},
                        **bootstrap(sub.domain,target,a,b,200 if smoke else 10000,42)))
            p=pred[chosen,primary]
            byscheme={}
            for sc in ['http','https']:
                mask=(d.scheme==sc)&(d.y==0)
                byscheme[sc]=p[mask].mean() if mask.any() else np.nan
            rec=p[d.y==1].mean()
            for http in (.01,.1,.5,.9):
                fp=http*byscheme['http']+(1-http)*byscheme['https']
                for prev in (.001,.01,.1,.5):
                    denom=prev*rec+(1-prev)*fp
                    stress.append(dict(cohort=c,http_share=http,prevalence=prev,fpr=fp,recall=rec,precision=prev*rec/denom if denom else np.nan))
            train_part=np.load(out/'results/partition-42.npz')['fit']
            for label in ('all',0,1):
                ai=train_part if label=='all' else train_part[dtrain.y.to_numpy()[train_part]==label]
                bi=np.arange(len(d)) if label=='all' else np.flatnonzero(d.y.to_numpy()==label)
                for j,col in enumerate(EXTENDED):
                    bins=np.unique(np.r_[-np.inf,np.quantile(train_arrays[0][train_part,j],np.arange(1,10)/10),np.inf])
                    js,wd=distributions(train_arrays[0][ai,j],ar[0][bi,j],bins)
                    drift.append(dict(cohort=c,label=label,feature=col,js_divergence=js,wasserstein=wd))
        print('Scored frozen policies on',c,flush=True)
    for file,rows in [('results/development',metrics),('results/paired_intervals',intervals),('results/latency',latency),
        ('protocol_invariant/pairs',pairs),('calibration/development',cal),('calibration/reliability_external',curves),
        ('results/development_membership',audit),('results/stress',stress),('source_bias/development_divergence',drift)]:
        pd.DataFrame(rows).to_csv(out/(file+'.csv'),index=False)
