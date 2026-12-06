"""Offline global and local explanations on a reproducible external URL sample."""
import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from common import HISTORICAL, SHIPPED, fingerprint, load_data, sample_indices
from features import feature_frame
from models import legacy_predictions, original_models


def sample_views(meta, smoke=False):
    """Draw each view from eligible row indices. A row can belong to several views."""
    subsets = {'all': sample_indices(len(meta), 250 if smoke else 2048)}
    for key, selection in [('http',meta.scheme == 'http'), ('https',meta.scheme == 'https'),
                           ('phishing',meta.y == 1), ('benign',meta.y == 0)]:
        ids = np.flatnonzero(selection)
        subsets[key] = ids[sample_indices(len(ids), 150 if smoke else 1024)]
    return subsets


def interpret(out, smoke=False):
    import matplotlib.pyplot as plt
    import shap
    models, cutoff = original_models()
    meta, x = load_data(out, 'phresh')
    subsets = sample_views(meta, smoke)
    importance, local, disagreement, selections, local_checks = [], [], [], [], []
    folder = out/'interpretability'
    overlaps = [(a, b, len(np.intersect1d(subsets[a], subsets[b])))
                for a, b in itertools.combinations(subsets, 2)]
    pd.DataFrame(overlaps, columns=['first','second','shared_rows']).to_csv(folder/'sample_overlap.csv', index=False)
    for group, ids in subsets.items():
        data = x.iloc[ids].reset_index(drop=True)
        raw = feature_frame(meta.url.iloc[ids])
        y = meta.y.iloc[ids].to_numpy()
        scores, verdict, winner = legacy_predictions(models, raw)
        scores['candidate'] = models['candidate'].predict_proba(data)[:,1]
        verdict['candidate'] = scores['candidate'] >= cutoff
        for i,member in enumerate(SHIPPED):
            selections.append(dict(group=group,member=member,wins=int((winner==i).sum()),n=len(ids)))
        for a,b in itertools.combinations(HISTORICAL,2):
            disagreement.append(dict(group=group,a=a,b=b,n=len(ids),a_only=int((verdict[a]&~verdict[b]).sum()),
                                     b_only=int((verdict[b]&~verdict[a]).sum()), disagree=np.mean(verdict[a]!=verdict[b])))
        for name in HISTORICAL:
            frame = data if name == 'candidate' else raw
            def append(method, values):
                importance.extend(dict(group=group,model=name,method=method,n=len(frame),feature=k,value=float(v))
                                  for k,v in zip(frame.columns,values,strict=True))
            if group == 'all':
                for error,mask in [('FP',(y==0)&verdict[name]),('FN',(y==1)&~verdict[name])]:
                    eligible = np.flatnonzero(mask)
                    if not len(eligible):
                        continue
                    k = eligible[np.argsort(scores[name][eligible],kind='stable')[len(eligible)//2]]
                    changes = frame.iloc[np.repeat(k,len(frame.columns))].copy()
                    for j,c in enumerate(frame.columns):
                        changes.iloc[j,j] = frame[c].median()
                    altered = (legacy_predictions(models,changes)[0]['ensemble'] if name=='ensemble' else
                               models[name].predict_proba(changes)[:,1 if name=='candidate' else 0])
                    for j,c in enumerate(frame.columns):
                        local_checks.append(dict(id=fingerprint(meta.url.iloc[ids[k]]),model=name,error=error,
                            feature=c,observed_score=scores[name][k],score_with_feature_at_median=altered[j],
                            winning_member=SHIPPED[winner[k]] if name=='ensemble' else name))
            if name in ('XGBoost', 'candidate'):
                m = models[name]
                if group == 'all':
                    append('normalized_gain', m.feature_importances_)
                # Native output is legitimate log odds for shipped trees, phishing log odds for candidate.
                sign = 1 if name == 'candidate' else -1
                explainer = shap.TreeExplainer(m)
                values = sign * explainer.shap_values(frame)
                base = float(sign * explainer.expected_value)
                append('mean_absolute_tree_shap', np.abs(values).mean(axis=0))
                if group == 'all':
                    shap.summary_plot(values,frame,max_display=12,show=False,rng=np.random.default_rng(42))
                    plt.xlabel('Contribution to phishing log odds')
                    plt.tight_layout()
                    plt.savefig(folder/f'shap-summary-{name}.png',dpi=135,bbox_inches='tight')
                    plt.close()
                    top = np.argsort(np.abs(values).mean(axis=0))[-2:][::-1]
                    fig, axes = plt.subplots(1,2,figsize=(10,3.6))
                    for ax,j in zip(axes,top):
                        ax.scatter(frame.iloc[:,j],values[:,j],s=6,alpha=.2,color='#24657c')
                        ax.set(xlabel=frame.columns[j],ylabel='SHAP value (phishing log odds)')
                    fig.tight_layout()
                    fig.savefig(folder/f'shap-dependence-{name}.png',dpi=145)
                    plt.close(fig)
                if group == 'all':
                    for kind, mask in [('FP',(y==0)&verdict[name]),('FN',(y==1)&~verdict[name])]:
                        eligible = np.flatnonzero(mask)
                        if not len(eligible):
                            continue
                        # Representative by median score among the sampled errors, stable ties.
                        i = eligible[np.argsort(scores[name][eligible],kind='stable')[len(eligible)//2]]
                        for j,c in enumerate(frame.columns):
                            local.append(dict(model=name,error=kind,id=fingerprint(meta.url.iloc[ids[i]]),
                                  scheme=meta.scheme.iloc[ids[i]],score=scores[name][i],base_log_odds=base,
                                  feature=c,contribution=values[i,j]))
            if name == 'LR':
                # Shipped estimator takes raw lexical columns. Its binary coefficient is for class 1 (benign).
                coef = -models[name].coef_[0]
                append('phishing_log_odds_per_sample_sd', coef*frame.std(ddof=0).to_numpy())
                if group == 'all':
                    append('phishing_log_odds_per_raw_unit',coef)
            # For single-class subsets use change in true-class score. AP there would be degenerate.
            loss = (lambda s: average_precision_score(y,s)) if np.unique(y).size == 2 else (
                lambda s: np.mean(s if y[0] else 1-s))
            original = loss(scores[name])
            rng = np.random.default_rng(42)
            values = []
            for c in frame:
                shifted = frame.copy()
                draws = []
                for _ in range(3):
                    shifted[c] = rng.permutation(frame[c].to_numpy())
                    if name == 'ensemble':
                        s = legacy_predictions(models, shifted)[0]['ensemble']
                    else:
                        s = models[name].predict_proba(shifted)[:,1 if name=='candidate' else 0]
                    draws.append(original-loss(s))
                values.append(np.mean(draws))
            append('permutation_drop_ap' if np.unique(y).size == 2 else 'permutation_drop_true_class_score',values)
    imp = pd.DataFrame(importance)
    imp.to_csv(out/'results'/'feature_importance.csv',index=False)
    pd.DataFrame(selections).to_csv(folder/'ensemble_selection.csv',index=False)
    pd.DataFrame(local_checks).to_csv(folder/'local_feature_checks.csv',index=False)
    pd.DataFrame(local).to_csv(folder/'local_errors.csv',index=False)
    pd.DataFrame(disagreement).to_csv(folder/'disagreement.csv',index=False)
    plot = imp.query("group == 'all' and method == 'permutation_drop_ap'")
    fig, axes = plt.subplots(1,5,figsize=(16,4),sharey=False)
    for (name, g),ax in zip(plot.groupby('model',sort=False),axes):
        top = g.nlargest(5,'value').sort_values('value')
        ax.barh(top.feature,top.value,color='#286b75')
        ax.set_title(name)
        ax.tick_params(labelsize=8)
        ax.set_xlabel('AP decrease')
    fig.tight_layout()
    fig.savefig(folder/'importance.png',dpi=145)
    plt.close(fig)
