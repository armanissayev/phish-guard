"""Calibration and one global cutoff learned on separate, named domain partitions."""
import numpy as np
from scipy.special import expit,logit
from scipy.stats import norm
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from data import SOURCES

BUDGETS=(.01,.05,.1)
POLICIES=('T1','T2','T3','T4','T5')
def ranking(y, scores):
    """AP is one on an all-positive sample; a two-class ROC curve is undefined."""
    from models import ranking as phase2_ranking
    if len(y) and np.all(np.asarray(y)==1):
        return dict(ap=1.,roc_auc=None)
    return phase2_ranking(y,scores)

def mappings(y,s):
    result={'raw':{}}
    if len(np.unique(y))<2: return result
    lr=LogisticRegression(C=1e5,max_iter=300).fit(logit(np.clip(s,1e-7,1-1e-7)).reshape(-1,1),y)
    if lr.coef_[0,0]>0:
        result['platt']=dict(slope=float(lr.coef_[0,0]),intercept=float(lr.intercept_[0]))
    iso=IsotonicRegression(out_of_bounds='clip').fit(s,y)
    result['isotonic']=dict(x=iso.X_thresholds_.tolist(),y=iso.y_thresholds_.tolist())
    return result

def apply(s,method,params):
    s=np.asarray(s,dtype=float)
    if method=='raw':return s
    if method=='platt':return expit(params['intercept']+params['slope']*logit(np.clip(s,1e-7,1-1e-7)))
    return np.interp(s,params['x'],params['y'])

def calibration_stats(y,s):
    p=np.clip(np.asarray(s,dtype=float),1e-7,1-1e-7)
    bins=np.minimum((p*10).astype(int),9)
    reliability=[(i,int((bins==i).sum()),float(p[bins==i].mean()),float(y[bins==i].mean()))
                 for i in range(10) if np.any(bins==i)]
    intercept=slope=None
    if len(set(y))==2 and np.ptp(p)>0:
        m=LogisticRegression(C=1e5,max_iter=200).fit(logit(p).reshape(-1,1),y)
        intercept=float(m.intercept_[0]);slope=float(m.coef_[0,0])
    return dict(n=len(y),prevalence=float(np.mean(y)),brier=float(np.mean((p-y)**2)),
                log_loss=float(log_loss(y,p,labels=[0,1])),ece=sum(n*abs(x-v) for _,n,x,v in reliability)/len(y),
                intercept=intercept,slope=slope),reliability

def environments(df):
    yield 'all',np.ones(len(df),bool)
    for s in SOURCES: yield f'source{s}',(df['mask'].to_numpy() & (1<<(s-1)))!=0
    for p in ('http','https','schemeless'): yield p,df.scheme.to_numpy()==p

def counts(df,s,t):
    y=df.y.to_numpy().astype(bool);a=np.asarray(s,dtype=float)>=t
    tp=int((a & y).sum());fp=int((a & ~y).sum());tn=int((~a & ~y).sum());fn=int((~a & y).sum())
    return dict(n=len(y),domains=df.domain.nunique(),tp=tp,fp=fp,tn=tn,fn=fn,
                recall=tp/(tp+fn) if tp+fn else np.nan,fpr=fp/(fp+tn) if fp+tn else np.nan,
                precision=tp/(tp+fp) if tp+fp else np.nan)

def thresholds(df,score,support=25):
    y=df.y.to_numpy();s=np.asarray(score,dtype=float)
    if not len(s) or not (y==0).any(): raise ValueError('No threshold-selection negatives')
    levels=np.unique(s)[::-1]
    sentinel=float(np.nextafter(1.,np.inf))
    levels=np.r_[sentinel,levels]
    def rates(mask,grid):
        values=np.sort(s[mask])
        return (len(values)-np.searchsorted(values,grid))/len(values)
    eligible={k:mask & (y==0) for k,mask in environments(df)
              if (mask & (y==0)).any() and (k=='all' or df.domain[mask & (y==0)].nunique()>=support)}
    sources=[k for k in eligible if k.startswith('source')]
    constrained=['all',*sources,*[k for k in ('http','https') if k in eligible]]
    fp={k:rates(mask,levels) for k,mask in eligible.items()}
    bal=np.mean([fp[k] for k in sources],axis=0) if sources else None
    grid=np.linspace(1,0,41)
    z=norm.ppf(1-.05/(len(constrained)*len(grid)))
    upper={}
    for k in constrained:
        mask=eligible[k];codes,doms=np.unique(df.domain[mask],return_inverse=True)
        # np.unique returns unique domains then inverse indices.
        ids=doms; sizes=np.bincount(ids);n=len(ids); neff=n*n/(sizes@sizes)
        p=rates(mask,grid); values=s[mask]
        variances=np.array([np.sum((np.bincount(ids,weights=values>=t,minlength=len(sizes))-q*sizes)**2)
                            for t,q in zip(grid,p)])/n**2
        wilson=(p+z*z/(2*neff)+z*np.sqrt(p*(1-p)/neff+z*z/(4*neff**2)))/(1+z*z/neff)
        upper[k]=np.maximum(wilson,p+z*np.sqrt(variances))
    outputs=[]
    def choose(grid,ok):
        if not np.any(ok) or not (y==1).any(): return sentinel
        feasible=grid[ok]; hit=rates(y==1,feasible)
        return float(feasible[np.argmax(hit)]) if np.max(hit)>0 else sentinel
    for b in BUDGETS:
        worst=np.max([fp[k] for k in ['all',*sources]],axis=0)<=b
        subgroup=worst.copy()
        for k in ('http','https'):
            if k in fp: subgroup &= fp[k] <= (.10 if k=='http' else b)
        decisions=[choose(levels,fp['all']<=b),
                   choose(levels,bal<=b) if bal is not None else sentinel,
                   choose(levels,worst),choose(levels,subgroup),
                   choose(grid,np.all([upper[k]<=(.1 if k=='http' else b) for k in constrained],axis=0))]
        for policy,t in zip(POLICIES,decisions):
            outputs.append(dict(policy=policy,budget=b,t=t,useful=t!=sentinel,eligible=','.join(constrained)))
    return outputs

def robustness(df,s,t,b=.05,support=25):
    env={k:counts(df[m],s[m],t) for k,m in environments(df) if m.any()}
    selected={k:r for k,r in env.items() if k=='all' or (k!='schemeless' and
              df.domain[(df.y==0)&(next(mask for key,mask in environments(df) if key==k))].nunique()>=support)}
    excess=max([0.,*[r['fpr']-(.1 if k=='http' else b) for k,r in selected.items() if np.isfinite(r['fpr'])]])
    eligible_recalls = {k:r['recall'] for k,r in env.items()
                        if (k.startswith('source') or k in ('http','https')) and r['tp']+r['fn']>=support}
    source_recalls = [v for k,v in eligible_recalls.items() if k.startswith('source')]
    return dict(passes=bool(excess<=1e-12 and env['all']['recall']>0 and np.isfinite(env['all']['fpr'])),
                excess=excess,worst_recall=min(eligible_recalls.values(),default=0.),macro_recall=np.mean(source_recalls) if source_recalls else np.nan,
                recall=env['all']['recall'],fpr=env['all']['fpr'],http_fpr=env.get('http',{}).get('fpr',np.nan),
                https_fpr=env.get('https',{}).get('fpr',np.nan))

def rank_key(r):
    return (not r['passes'],round(r['excess'],8),-round(r['worst_recall'],2),-round(r['recall'],2),r['bytes'],r['model'],r['policy'])
