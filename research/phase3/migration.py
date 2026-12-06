"""Exact Phase 2 recipe on its original population, with canonical groups at seed 42."""
import time
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from data import HERE, digest, read_json, write_json
from common import isolation_groups,load_data,split,indices_digest
from models import freeze, metrics

def migrate(out,smoke):
    src=HERE.parent
    if smoke:
        # The full historical comparator is meaningless on a smoke sample.
        return
    original,x=load_data(src,'pool'); y=original.y.to_numpy()
    g=isolation_groups(original.url,original.domain)
    tr,va=split(g,42); old_tr,old_va=split(original.domain.to_numpy(),42)
    _,inv,n=np.unique(g[tr],return_inverse=True,return_counts=True)
    weight=(1/np.sqrt(n[inv])).astype('float32'); weight/=weight.mean()
    results=[]; outputs=out/'artifacts'
    for name in 'ABCDE':
        old=read_json(src/'artifacts'/f'{name}-42.json');run=old['run'];cols=run['columns']
        path=outputs/f'migration-{name}.ubj'; model=XGBClassifier(**run['parameters'])
        if path.exists() and path.with_suffix('.json').exists():
            assert digest(path)==read_json(path.with_suffix('.json'))['sha256']
            model.load_model(path)
        else:
            model.fit(x[cols].iloc[tr],y[tr],sample_weight=weight if run['weighted'] else None,
                      eval_set=[(x[cols].iloc[va],y[va])],verbose=False)
        score=model.predict_proba(x[cols].iloc[va])[:,1]
        cuts={str(b):freeze(y[va],score,b) for b in (.01,.05,.1)}
        model.get_booster().set_attr(phishguard_threshold=repr(cuts['0.05']))
        model.save_model(path)
        write_json(path.with_suffix('.json'),dict(sha256=digest(path),thresholds=cuts,columns=cols,
                   train_sha256=indices_digest(tr),validation_sha256=indices_digest(va)))
        for b,t in cuts.items():
            results.append(dict(model=name,budget=float(b),cutoff=t,old_cutoff=old['thresholds'][b],
                                **metrics(y[va],score>=t,score)))
        print('Canonical migration fit',name,flush=True)
    pd.DataFrame(results).to_csv(out/'results/migration.csv',index=False)
    write_json(out/'results/migration_split.json',dict(old_train=len(old_tr),new_train=len(tr),
        old_validation=len(old_va),new_validation=len(va),moved_rows=len(np.setxor1d(old_tr,tr)),
        old_weight_groups=original.domain.nunique(),new_weight_groups=len(set(g)),
        canonical_overlap=len(set(g[tr])&set(g[va])),old_seed42_sha256=indices_digest(old_tr),new_seed42_sha256=indices_digest(tr)))
