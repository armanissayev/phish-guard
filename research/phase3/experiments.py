"""Domain-disjoint fits, held-out sources, calibration, policy selection and freeze."""
import hashlib
import json
import resource
import time
from pathlib import Path
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from data import (HERE,REPS,ROLES,SOURCES,check_split,checksum,digest,matrix,partition,pool,
                  read_json,take,write_json)
from mining import catalog
from models import ranking,freeze as pooled_threshold
from operating import BUDGETS,apply,calibration_stats,counts,environments,mappings,rank_key,robustness,thresholds

INTERVENTIONS={'source':'source','joint':'source_domain','balance':'cell','subsample':'balanced_half',
               'size_control':'uniform_half','mined':'mined'}
def weights(d,policy):
    n=len(d); domain_count=d.domain.map(d.domain.value_counts()).to_numpy(dtype=float)
    base=1/np.sqrt(domain_count)
    if policy in ('none','uniform_half','balanced_half','source','cell'): w=np.ones(n)
    else: w=base.copy()
    if policy in ('source','source_domain','cell'):
        shares=np.column_stack([(d['mask'].to_numpy() & (1<<j))!=0 for j in range(4)]).astype(float)
        shares/=np.maximum(shares.sum(axis=1,keepdims=True),1)
        sourcew=np.zeros(n)
        if policy=='cell':
            strata=pd.factorize(pd.MultiIndex.from_frame(d[['y','scheme','home']]))[0]
        else:strata=np.zeros(n,dtype=int)
        for j in range(4):
            mass=np.bincount(strata,weights=shares[:,j])
            sourcew+=shares[:,j]/np.sqrt(np.maximum(mass[strata],1))
        valid=sourcew>0
        if valid.any(): sourcew[valid]/=sourcew[valid].mean()
        sourcew[~valid]=1
        w*=np.clip(sourcew,.2,5.)
    return w/w.mean()

def fit_one(out,tag,rep,train,stop,train_x,stop_x,policy,smoke):
    if set(train.domain)&set(stop.domain) or set(train.key)&set(stop.key):raise ValueError('Fit/stopping leakage')
    params=dict(n_estimators=8 if smoke else 100,max_depth=5,learning_rate=.1,min_child_weight=8,
        subsample=.85,colsample_bytree=.9,reg_lambda=4,tree_method='hist',eval_metric='logloss',
        early_stopping_rounds=3 if smoke else 12,n_jobs=3,random_state=42)
    w=weights(train,policy)
    path=out/'artifacts'/f'{tag}.ubj'
    run=dict(params=params,representation=rep,policy=policy,fit_membership=checksum(zip(train.key,train.y,train['mask'])),
             stop_membership=checksum(zip(stop.key,stop.y)),weights_sha256=hashlib.sha256(w.tobytes()).hexdigest(),
             feature_code=digest(HERE/'data.py'))
    model=XGBClassifier(**params)
    if path.exists() and path.with_suffix('.json').exists():
        info=read_json(path.with_suffix('.json'))
        if info['run']==run and info['sha256']==digest(path):
            model.load_model(path);return model,info
    start=time.perf_counter()
    model.fit(train_x,train.y,sample_weight=w,eval_set=[(stop_x,stop.y)],verbose=False)
    sec=time.perf_counter()-start; temp=path.with_name(path.stem+'-tmp.ubj')
    model.save_model(temp);temp.replace(path)
    src_mass={}
    memberships=train['mask'].map(lambda v:int(v).bit_count()).to_numpy()
    for s in SOURCES:
        use=(train['mask'].to_numpy()&(1<<(s-1)))!=0
        src_mass[str(s)]=np.sum(w[use]/memberships[use])
    info=dict(run=run,fit_n=len(train),stop_n=len(stop),sha256=digest(path),bytes=path.stat().st_size,fit_seconds=sec,
              peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,best_iteration=model.best_iteration,
              effective_sample_size=w.sum()**2/(w@w),source_weight=src_mass,mined_weight=w[memberships==0].sum(),
              class_weight={str(y):w[train.y.to_numpy()==y].sum() for y in (0,1)})
    write_json(path.with_suffix('.json'),info)
    return model,info

def split_record(d,parts,tag):
    return [dict(tag=tag,role=k,n=len(v),domains=d.domain.iloc[v].nunique(),ordered_keys_sha256=checksum(d.key.iloc[v])) for k,v in parts.items()]

def lodo(out,seeds,smoke):
    d,ar=pool(out);domain_source=pd.read_pickle(out/'work/domain_sources.pkl');rows=[];splits=[];audits=[]
    for src in SOURCES:
        bit=1<<(src-1);exposed=domain_source.index[(domain_source & bit)!=0]
        test_mask=(d['mask'].to_numpy()&bit)!=0; eligible=~d.domain.isin(exposed).to_numpy()
        parts=partition(d,42,eligible,smoke); ordinary=partition(d,42,smoke=smoke,fit_cap=len(parts['fit']))
        n=min(len(parts['fit']),len(ordinary['fit']));parts['fit']=take(parts['fit'],n,42)
        test=take(np.flatnonzero(test_mask),3000 if smoke else 50000,42)
        audits.append(dict(source=src,holdout_rows=int(test_mask.sum()),removed_other_rows=int((~eligible & ~test_mask).sum()),
            removed_other_domains=d.domain[(~eligible)&(~test_mask)].nunique(),shared_key_rows=int((test_mask & (d['mask']!=bit)).sum()),
            raw_held_domains=len(exposed),retained_fit=n,test_n=len(test),fit_test_domain_overlap=len(set(d.domain.iloc[parts['fit']])&set(d.domain.iloc[test]))))
        for design,pt in [('lodo',parts),('size_reference',ordinary)]:
            cases={'held_source':test} if design=='lodo' else {'ordinary_selection':pt['select'],'same_source_selection':pt['select'][test_mask[pt['select']]]}
            if design=='lodo':
                check_split(d,dict(pt,held_source=test))
                assert all(not (d['mask'].iloc[v].to_numpy()&bit).any() for v in pt.values())
            splits+=split_record(d,pt,f'{design}-s{src}')
            for name,rep in REPS.items():
                x=matrix(ar,rep); a,b=pt['fit'],pt['stop']
                m,info=fit_one(out,f'{design}{src}-{name}',rep,d.iloc[a],d.iloc[b],x[a],x[b],
                               'domain' if name in ('C','D','F') else 'none',smoke)
                t=pt['threshold'];s=m.predict_proba(x[t])[:,1]
                cuts={b:pooled_threshold(d.y.to_numpy()[t],s,b) for b in BUDGETS}
                for env,idx in cases.items():
                    if not len(idx):continue
                    part=d.iloc[idx];s=m.predict_proba(x[idx])[:,1]
                    for subgroup,mask in environments(part):
                        if subgroup.startswith('source') or not mask.any():continue
                        local=part[mask];v=s[mask];rank=ranking(local.y.to_numpy(),v)
                        for budget,cut in cuts.items():
                            rows.append(dict(source=src,design=design,cohort=env,group=subgroup,model=name,budget=budget,
                                             cutoff=cut,fit_rows=n,**counts(local,v,cut),**rank))
        print('Completed held-out source',src,flush=True)
    for f,v in [('metrics',rows),('splits',splits),('overlap',audits)]:
        pd.DataFrame(v).to_csv(out/'lodo'/f'{f}.csv',index=False)

def evaluate_internal(out,tag,name,m,info,rep,d,ar,pt,smoke):
    x=matrix(ar,rep);sets={k:d.iloc[pt[k]] for k in ('cal','threshold','select')}
    raw={k:m.predict_proba(x[pt[k]])[:,1].astype(float) for k in sets}
    maps=mappings(sets['cal'].y.to_numpy(),raw['cal'])
    cal_rows=[];rel=[];selection=sets['select']
    losses={}
    for method,params in maps.items():
        s=apply(raw['select'],method,params)
        for env,mask in environments(selection):
            if not mask.any():continue
            stats,bins=calibration_stats(selection.y.to_numpy()[mask],s[mask])
            cal_rows.append(dict(model=name,environment=env,method=method,**stats))
            if env=='all':
                losses[method]=stats['log_loss']
                rel.extend(dict(model=name,method=method,bin=i,n=n,predicted=p,observed=q) for i,n,p,q in bins)
    method=min(losses,key=lambda v:(losses[v],v!='raw',v))
    s=apply(raw['threshold'],method,maps[method])
    tx=thresholds(sets['threshold'],s)
    ss=apply(raw['select'],method,maps[method])
    result=[]
    for rule in tx:
        row=robustness(selection,ss,rule['t'],rule['budget'])
        result.append(dict(model=name,rep=rep,bytes=info['bytes'],method=method,**rule,**row))
    return dict(tag=tag,model_sha256=info['sha256'],rep=rep,calibrators=maps,chosen_calibration=method,cutoffs=tx),result,cal_rows,rel

def train(out,seeds,smoke):
    d,ar=pool(out); mined=catalog(out,smoke)
    for seed in seeds:
        pt=partition(d,seed,smoke=smoke)
        if mined: check_split(pd.concat([d,mined[0]],ignore_index=True),dict(pt,mined=np.arange(len(d),len(d)+len(mined[0]))))
        rows=[];cal=[];reli=[];rules={};splits=split_record(d,pt,str(seed)); comp=[]
        configs=[(name,rep,'domain' if name in ('C','D','F') else 'none') for name,rep in REPS.items()]
        configs += [(name,'invariant',policy) for name,policy in INTERVENTIONS.items() if policy!='mined' or mined]
        for name,rep,policy in configs:
            ids=pt['fit']; stop=pt['stop']; x=matrix(ar,rep)
            if policy in ('balanced_half','uniform_half'):
                p=weights(d.iloc[ids],'cell') if policy=='balanced_half' else np.ones(len(ids))
                ids=np.sort(np.random.default_rng(seed).choice(ids,len(ids)//2,p=p/p.sum(),replace=False))
            fit=d.iloc[ids];train_x=x[ids];use_policy=policy
            if policy=='mined' or name.startswith('combined_'):
                fit=pd.concat([fit,mined[0]],ignore_index=True)
                train_x=np.concatenate([train_x,matrix(mined[1],rep)])
            if policy=='mined':use_policy='domain'
            tag=f'{name}-{seed}';m,info=fit_one(out,tag,rep,fit,d.iloc[stop],train_x,x[stop],use_policy,smoke)
            for env,mask in environments(fit):
                if not mask.any():continue
                w=weights(fit,use_policy); part=fit[mask]
                for (cl,scheme,home),g in part.assign(w=w[mask]).groupby(['y','scheme','home'],observed=True):
                    comp.append(dict(model=name,environment=env,y=cl,scheme=scheme,home=home,n=len(g),weight=g.w.sum()))
            rule,rs,cs,rl=evaluate_internal(out,tag,name,m,info,rep,d,ar,pt,smoke)
            rows+=rs;cal+=cs;reli+=rl;rules[name]=rule
            if name=='mined':
                best={k:min((r for r in rows if r['model']==k and r['budget']==.05),key=rank_key)
                      for k in ('F','source','joint','balance','mined')}
                chosen=min(('source','joint','balance'),key=lambda k:rank_key(best[k]))
                if rank_key(best[chosen])[:4]<rank_key(best['F'])[:4] and rank_key(best['mined'])[:4]<rank_key(best['F'])[:4]:
                    configs.append(('combined_'+chosen,'invariant',INTERVENTIONS[chosen]))
            print('Fitted and selected cutoffs',tag,flush=True)
        for path,data in [(f'thresholds/selection-{seed}',rows),(f'calibration/internal-{seed}',cal),
                          (f'calibration/reliability-{seed}',reli),(f'data_interventions/composition-{seed}',comp),
                          (f'results/splits-{seed}',splits)]:
            pd.DataFrame(data).to_csv(out/(path+'.csv'),index=False)
        write_json(out/'thresholds'/f'rules-{seed}.json',rules)
        np.savez_compressed(out/'results'/f'partition-{seed}.npz',**pt)

def freeze(out,seeds,smoke):
    if 42 not in seeds:raise ValueError('Primary seed 42 required for freeze')
    ranked=pd.read_csv(out/'thresholds/selection-42.csv').query('budget==.05').to_dict('records')
    ranked=sorted(ranked,key=rank_key); best=ranked[0]
    paths=[out/'thresholds'/f'rules-{seed}.json' for seed in seeds]
    paths+=list((out/'artifacts').glob('*.json'))
    files={str(p.relative_to(out)):digest(p) for p in paths}
    pd.DataFrame(ranked).to_csv(out/'thresholds/selection_history.csv',index=False)
    write_json(out/'configs/freeze.json',dict(model=best['model'],policy=best['policy'],validation_qualifies=bool(best['passes']),
        primary_seed=42,seeds=seeds,ranking='see selection_history.csv',files=files,population=read_json(out/'results/population.json'),
        selection_features_sha256=digest(HERE/'data.py'),protocol_sha256=digest(HERE/'EXPERIMENTAL_PROTOCOL.md')))
