"""Source fingerprints, class-conditional source prediction and drift."""
import itertools
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from data import COLS,EXTENDED,INV,SOURCES,matrix,partition,pool,take

def distributions(a,b,bins):
    ha=np.histogram(a,bins)[0];hb=np.histogram(b,bins)[0]
    return float(jensenshannon(ha,hb,base=2)**2),float(wasserstein_distance(a,b))

def diagnostics(out,smoke):
    d,arrays=pool(out);pt=partition(d,42,smoke=smoke)
    values=np.column_stack((arrays[0],arrays[1][:,[0,3,4,21,22]]))
    columns=EXTENDED+['parsed_host_length','host_entropy','path_entropy','special_fraction','digit_fraction']
    sets={};sizes=[];profiles=[];corr=[];div=[]
    for source in SOURCES:
        mask=(d['mask'].to_numpy()&(1<<(source-1)))!=0
        for label in ('all',0,1):
            idx=np.flatnonzero(mask if label=='all' else mask & (d.y.to_numpy()==label))
            if not len(idx): continue
            part=d.iloc[idx];ids=take(idx,30000,42)
            sizes.append(dict(source=source,label=label,n=len(idx),domains=part.domain.nunique(),
                prevalent_phishing=part.y.mean(),**{s:float((part.scheme==s).mean()) for s in ('http','https','schemeless')}))
            sample=pd.DataFrame(values[ids],columns=columns)
            for c in columns: profiles.append(dict(source=source,label=label,feature=c,n=len(ids),mean=sample[c].mean(),
                                                    median=sample[c].median(),sd=sample[c].std()))
            if label=='all':
                cc=sample.corr()
                corr.extend(dict(source=source,left=a,right=b,r=cc.at[a,b]) for a,b in itertools.combinations(columns,2))
            sets[source,label]=ids
    for j,col in enumerate(columns):
        edges=np.unique(np.r_[-np.inf,np.quantile(values[pt['fit'],j],np.linspace(.1,.9,9)),np.inf])
        for a,b in itertools.combinations(SOURCES,2):
            for label in ('all',0,1):
                if (a,label) not in sets or (b,label) not in sets:continue
                js,w=distributions(values[sets[a,label],j],values[sets[b,label],j],edges)
                div.append(dict(first=a,second=b,label=label,feature=col,js_divergence=js,wasserstein=w))
    folder=out/'source_bias'
    for name,rows in [('sources',sizes),('profiles',profiles),('correlations',corr),('divergence',div)]:
        pd.DataFrame(rows).to_csv(folder/(name+'.csv'),index=False)
    scores=[];conf=[];imp=[]
    single=d['mask'].isin([1,2,4,8]).to_numpy()
    labels=np.floor(np.log2(d['mask'])).astype(int).to_numpy()
    for task in ('all',0,1):
        use=single if task=='all' else single & (d.y.to_numpy()==task)
        tr=pt['fit'];te=pt['select']
        tr=take(tr[use[tr]],30000,42);te=take(te[use[te]],12000,42)
        classes,train_y=np.unique(labels[tr],return_inverse=True)
        if len(classes)<2 or not len(te):continue
        prior=np.bincount(train_y)/len(tr)
        def record(rep,method,pred):
            actual=labels[te];consider=np.union1d(classes,np.unique(actual))
            cm=confusion_matrix(actual,pred,labels=consider)
            p,r,f,_=precision_recall_fscore_support(actual,pred,labels=consider,zero_division=0)
            scores.append(dict(task=task,rep=rep,method=method,train=len(tr),test=len(te),
                macro_f1=f.mean(),balanced_accuracy=r[cm.sum(axis=1)>0].mean()))
            for i,k in enumerate(consider):
                for j,l in enumerate(consider):
                    conf.append(dict(task=task,rep=rep,method=method,actual=int(k+1),predicted=int(l+1),
                                     n=cm[i,j],source_precision=p[i],source_recall=r[i]))
        record('prior','majority',np.repeat(classes[np.argmax(prior)],len(te)))
        record('prior','random',np.random.default_rng(42).choice(classes,len(te),p=prior))
        for rep in COLS:
            x=matrix(arrays,rep);scaler=StandardScaler().fit(x[tr])
            lr=LogisticRegression(max_iter=500,random_state=42).fit(scaler.transform(x[tr]),train_y)
            record(rep,'LR',classes[lr.predict(scaler.transform(x[te]))])
            tree=XGBClassifier(n_estimators=12 if smoke else 60,max_depth=4,n_jobs=2,random_state=42,tree_method='hist')
            tree.fit(x[tr],train_y);record(rep,'XGB',classes[tree.predict(x[te])])
            for meth,weights in [('LR',np.abs(lr.coef_).mean(axis=0)),('XGB',tree.feature_importances_)]:
                imp.extend(dict(task=task,rep=rep,method=meth,feature=c,value=w) for c,w in zip(COLS[rep],weights))
    for file,rows in [('classifier',scores),('confusion',conf),('importance',imp)]:
        pd.DataFrame(rows).to_csv(folder/(file+'.csv'),index=False)
    ids=pt['fit'];te=pt['select'];ids=ids[d.scheme.iloc[ids].to_numpy()!='schemeless'];te=te[d.scheme.iloc[te].to_numpy()!='schemeless']
    from sklearn.metrics import roc_auc_score,average_precision_score
    y=(d.scheme=='https').to_numpy()
    results=[]
    for rep in COLS:
        x=matrix(arrays,rep);sc=StandardScaler().fit(x[ids]);lr=LogisticRegression(max_iter=350).fit(sc.transform(x[ids]),y[ids])
        pred=lr.predict_proba(sc.transform(x[te]))[:,1]
        results.append(dict(rep=rep,n=len(te),prevalence=y[te].mean(),auc=roc_auc_score(y[te],pred),ap=average_precision_score(y[te],pred)))
    pd.DataFrame(results).to_csv(out/'protocol_invariant/probe.csv',index=False)
