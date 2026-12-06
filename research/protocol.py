"""Paired scheme sensitivity on offline strings and independently captured metadata."""
import csv
from collections import defaultdict

import numpy as np
import pandas as pd

from common import fingerprint, load_data, sample_indices
from evaluation import ablations
from features import candidate_feature_frame, feature_frame
from models import legacy_predictions, original_models
from prepare import describe_url


def versions(url):
    # Preserve the suffix byte for byte. Avoid conflating scheme case with the protocol.
    if not url.startswith(('http://', 'https://')):
        return None
    suffix = url.split('://',1)[1]
    return 'http://' + suffix, 'https://' + suffix


def captured(inputs, eligible):
    """Only exact suffix matches with records for both schemes in the same crawl."""
    for month in ('10','11'):
        found = defaultdict(dict)
        files = sorted((inputs/'expanded').glob(f'wide-events-{month}-*.csv'))
        if not files:
            raise FileNotFoundError(f'Missing crawl evidence files for {month}')
        for path in files:
            with path.open(newline='') as stream:
                for r in csv.DictReader(stream):
                    pair = versions(r['url'])
                    if not pair or r['domain'] not in eligible[month] or not r['captured_at'].startswith('2026'+month):
                        continue
                    if r['scheme'] == 'https' and (r['event'] != 'page' or r['status'] != '200'):
                        continue
                    if r['scheme'] == 'http' and r['event'] not in ('page', 'redirect'):
                        continue
                    found[pair][r['scheme']] = r
        for (http, https), d in sorted(found.items()):
            if set(d) == {'http','https'}:
                yield dict(http=http,https=https,cohort='expanded'+month,kind='crawl',
                           y=0,original_scheme='both',shape=describe_url(http)[1],
                           evidence=d['http']['event'],http_capture=d['http']['captured_at'],
                           https_capture=d['https']['captured_at'])


def protocol(out, inputs, smoke, snapshot=False):
    import matplotlib.pyplot as plt
    models, stored = original_models()
    fitted = ablations(out, 42)
    examples, eligible = [], {}
    for cohort in ('phresh','expanded10','expanded11'):
        meta, _ = load_data(out, cohort)
        if cohort.startswith('expanded'):
            eligible[cohort[-2:]] = set(meta.loc[meta.y == 0, 'domain'])
        ids = sample_indices(len(meta), 180 if smoke else 3000)
        for r in meta.iloc[ids].itertuples():
            v = versions(r.url)
            if v:
                examples.append(dict(http=v[0],https=v[1],cohort=cohort,kind='synthetic',
                                     y=r.y,original_scheme=r.scheme,shape=r.shape,evidence='',
                                     http_capture='',https_capture=''))
    if snapshot:
        from reproducibility.snapshot import capture_records
        observed = list(capture_records())
    else:
        observed = list(captured(inputs,eligible))
    if smoke:
        observed = [observed[i] for i in sample_indices(len(observed),180)]
    examples += observed
    data = pd.DataFrame(examples)
    data['id'] = data.http.map(fingerprint)
    data['case_id'] = [fingerprint(f'{r.cohort}/{r.kind}/{r.original_scheme}/{r.id}') for r in data.itertuples()]
    frames = [candidate_feature_frame(data[c]) for c in ('http','https')]
    legacy = [feature_frame(data[c]) for c in ('http','https')]
    changed = pd.DataFrame({'feature':frames[0].columns,'pairs_changed':(frames[0]!=frames[1]).sum().values})
    changed.to_csv(out/'protocol_sensitivity'/'changed_features.csv',index=False)
    def score(h, f):
        scores, pred, _ = legacy_predictions(models,h)
        scores['candidate'] = models['candidate'].predict_proba(f)[:,1]
        pred['candidate'] = scores['candidate'] >= stored
        for name,(m,info) in fitted.items():
            scores[name] = m.predict_proba(f[info['run']['columns']])[:,1]
            pred[name] = scores[name] >= info['thresholds']['0.05']
        return scores,pred
    s0,p0 = score(legacy[0], frames[0])
    s1,p1 = score(legacy[1], frames[1])
    # Ordered path through feature space: HTTP -> only flag changed -> all HTTPS features.
    direct,_ = score(legacy[0].assign(is_https=1),frames[0].assign(is_https=np.float32(1)))
    pieces = []
    for name in s0:
        part = data.drop(columns=['http','https']).copy()
        part = part.assign(model=name,http_score=s0[name],https_score=s1[name],http_alert=p0[name],
                           https_alert=p1[name],only_flag_score=direct[name])
        pieces.append(part)
    pairs = pd.concat(pieces,ignore_index=True)
    folder = out/'protocol_sensitivity'
    pairs.to_csv(folder/'paired_predictions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    summary = []
    for (kind,model,cohort),g in pairs.groupby(['kind','model','cohort']):
        groups = [('all',g)]
        for col in ['y','original_scheme','shape','evidence']:
            groups.extend((f'{col}={k}',v) for k,v in g.groupby(col) if str(k))
        for key,v in groups:
            a,b = v.http_alert,v.https_alert
            delta = v.https_score-v.http_score
            summary.append(dict(kind=kind,model=model,cohort=cohort,group=key,n=len(v),mean=delta.mean(),
                median=delta.median(),p05=delta.quantile(.05),p95=delta.quantile(.95),
                mean_direct=(v.only_flag_score-v.http_score).mean(),
                mean_remaining=(v.https_score-v.only_flag_score).mean(),
                flip=(a!=b).mean(),phishing_to_benign=int((a&~b).sum()),benign_to_phishing=int((~a&b).sum()),
                http_alerts=int(a.sum()),http_clear=int((~a).sum()),
                conditional_p_to_b=(~b[a]).mean(),conditional_b_to_p=b[~a].mean()))
    pd.DataFrame(summary).to_csv(folder/'sensitivity.csv',index=False)
    fig,axes = plt.subplots(1,2,figsize=(12,4.5),sharey=True)
    for kind,ax in zip(('synthetic','crawl'),axes):
        for name in ['ensemble','XGBoost','candidate','E']:
            g = pairs[(pairs.kind==kind)&(pairs.model==name)&(pairs.cohort=='expanded11')]
            if len(g):
                delta = np.sort(g.https_score-g.http_score)
                ax.step(delta,np.arange(1,len(delta)+1)/len(delta),where='post',label=name)
        ax.set(title=kind.capitalize()+' pairs, expanded November',xlabel='HTTPS score minus HTTP score')
        ax.axvline(0,c='grey',lw=.8)
        ax.legend()
    axes[0].set_ylabel('Cumulative fraction of pairs')
    fig.tight_layout()
    fig.savefig(folder/'score-differences.png',dpi=150)
    plt.close(fig)


def protocol_probe(out, smoke):
    """Diagnostic linear readout of the observed scheme using existing features."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from common import EXTENDED, split, write_json
    from models import ranking
    meta,x = load_data(out,'pool')
    tr,va = split(meta.domain.to_numpy(),42)
    explicit = meta.scheme.isin(['http','https']).to_numpy()
    tr = tr[explicit[tr]]
    va = va[explicit[va]]
    tr = tr[sample_indices(len(tr),600 if smoke else 50000)]
    cols = [c for c in EXTENDED if c != 'is_https']
    y = (meta.scheme == 'https').to_numpy()
    model = make_pipeline(StandardScaler(),LogisticRegression(max_iter=500,random_state=42))
    model.fit(x.iloc[tr][cols],y[tr])
    score = model.predict_proba(x.iloc[va][cols])[:,1]
    write_json(out/'protocol_sensitivity'/'scheme_probe.json',dict(train_rows=len(tr),validation_rows=len(va),
       https_validation_fraction=float(y[va].mean()),**ranking(y[va],score),target='observed HTTPS within explicit HTTP(S)',
       features=cols,method='standardized logistic regression, training-only scaler, seed-42 domain split'))
