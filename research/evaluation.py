"""Frozen operating points, separate descriptive matching and paired uncertainty."""
import time

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from common import (BUDGETS, COHORTS, HISTORICAL, ROOT, SHIPPED, ablation_split, indices_digest,
                    isolation_groups, load_data, read_json, separated, write_json)
from features import feature_frame
from models import cap, freeze, legacy_predictions, metrics, original_models, ranking

COMPARISONS = [('A','B'), ('A','C'), ('B','D'), ('C','D'), ('D','E')]


def ablations(out, seed):
    models = {}
    for name in 'ABCDE':
        path = out/'artifacts'/f'{name}-{seed}.ubj'
        m = XGBClassifier(n_jobs=4)
        m.load_model(path)
        models[name] = (m, read_json(path.with_suffix('.json')))
    return models


def bootstrap(domains, y, a, b, replicates=10000, seed=42):
    """Empirical domain bootstrap. Compress identical joint domain count vectors exactly."""
    frame = pd.DataFrame(dict(domain=np.asarray(domains), pos=y, neg=1-y,
                              tp_a=y*a, fp_a=(1-y)*a, tp_b=y*b, fp_b=(1-y)*b))
    clusters = frame.groupby('domain', sort=False).sum().to_numpy(dtype='int64')
    patterns, counts = np.unique(clusters, axis=0, return_counts=True)
    rng = np.random.default_rng(seed)
    samples = []
    for start in range(0, replicates, 100):
        multiplicity = rng.multinomial(len(clusters), counts/counts.sum(), size=min(100, replicates-start))
        p, n, ta, fa, tb, fb = (multiplicity @ patterns).T
        with np.errstate(invalid='ignore', divide='ignore'):
            samples.extend(np.column_stack((tb/(tb+fb)-ta/(ta+fa), (tb-ta)/p, (fb-fa)/n)))
    intervals = {}
    for i, key in enumerate(('precision','recall','fpr')):
        values = np.asarray(samples)[:,i]
        values = values[np.isfinite(values)]
        bounds = np.quantile(values, [.025,.975]).tolist() if len(values) else [None,None]
        intervals.update({key+'_low': bounds[0], key+'_high': bounds[1], key+'_valid': len(values)})
    return intervals


def training_membership(cohort, model, smoke):
    if cohort != 'validation':
        return 'outside_four_source_files'
    if model in SHIPPED or model == 'ensemble':
        return 'shipped_training_membership_unknown'
    if model == 'candidate' and smoke:
        # The archived candidate used the full pool's historical split.
        return 'archived_candidate_membership_unverified'
    return 'held_out_from_fit'


def strata(meta, x, membership):
    yield 'all', np.ones(len(meta), dtype=bool)
    mask = np.zeros(len(meta), dtype=bool)
    for scheme in ('http','https'):
        for shape in ('home','deep'):
            keep = (meta.scheme == scheme).to_numpy() & (meta['shape'] == shape).to_numpy()
            mask |= keep
            yield f'{scheme}_{shape}', keep
    yield 'other', ~mask
    for scheme in ('http','https'):
        yield scheme + '_all', (meta.scheme == scheme).to_numpy()
    yield 'short_le64', (x.url_length <= 64).to_numpy()
    yield 'long_gt64', (x.url_length > 64).to_numpy()
    yield membership, np.ones(len(meta), dtype=bool)


def evaluate(out, seeds, smoke=False):
    old, stored = original_models()
    pool, xpool = load_data(out, 'pool')
    recorded = pool.domain.to_numpy()
    canonical = isolation_groups(pool.url, recorded)
    rows, intervals, latency = [], [], []
    for seed in seeds:
        tr, va, _ = ablation_split(recorded, canonical, seed)
        training = set(canonical[tr])
        fitted = ablations(out, seed)
        if seed != 42:
            train_hash, validation_hash = indices_digest(tr), indices_digest(va)
            for name, (_, info) in fitted.items():
                run = info['run']
                if (run.get('train_indices_sha256'), run.get('validation_indices_sha256')) != (train_hash, validation_hash):
                    raise ValueError(f'{name}-{seed} requires a fit on the corrected domain split')
        thresholds = {}
        for cohort in ['validation', *COHORTS]:
            if cohort == 'validation':
                meta, x = pool.iloc[va], xpool.iloc[va]
                cohort_domains = canonical[va]
            else:
                meta, x = load_data(out, cohort)
                cohort_domains = isolation_groups(meta.url, meta.domain)
            separated(cohort_domains, training)
            y = meta.y.to_numpy()
            old_scores = None
            if seed == 42 or cohort != 'validation':
                old_scores = pd.read_pickle(out/'cache'/f'historical-{cohort}.pkl')
            scores = {name: old_scores[name].to_numpy() for name in HISTORICAL} if seed == 42 else {}
            for name, (model, info) in fitted.items():
                scores[name] = model.predict_proba(x[info['run']['columns']])[:,1]
            if cohort == 'validation':
                thresholds = {name: {str(b): freeze(y, s, b) for b in BUDGETS} for name, s in scores.items()}
                for name, (_, info) in fitted.items():
                    assert thresholds[name] == info['thresholds']
                write_json(out/'ablation'/f'thresholds-{seed}.json', thresholds)
            data = pd.DataFrame(scores)
            if old_scores is not None:
                data['native_ensemble'] = old_scores.pred_ensemble.to_numpy()
            data.to_pickle(out/'cache'/f'scores-{seed}-{cohort}.pkl')
            native = data.native_ensemble.to_numpy() if old_scores is not None else None
            ensemble_fp = metrics(y, native)['fp'] if native is not None else None
            for name, s in scores.items():
                rules = [('validation_frozen', b, thresholds[name][str(b)]) for b in BUDGETS]
                if cohort != 'validation':
                    rules.append(('external_matched_to_native_ensemble', None, cap(y,s,ensemble_fp)))
                if name == 'ensemble':
                    rules.append(('production', None, None))
                membership = training_membership(cohort, name, smoke)
                for group, mask in strata(meta, x, membership):
                    rank = ranking(y[mask],s[mask])
                    for rule,b,cut in rules:
                        pred = native if cut is None else s >= cut
                        rows.append(dict(seed=seed,cohort=cohort,model=name,group=group,
                                         training_membership=membership,policy=rule,
                                         validation_fpr_budget=b,threshold=cut,**metrics(y[mask],pred[mask]),**rank))
            if seed == 42 and cohort in ('phresh','expanded11','validation'):
                pred = {name: s >= thresholds[name]['0.05'] for name,s in scores.items()}
                pred['ensemble_native'] = native
                pairs = COMPARISONS + [('ensemble_native','XGBoost'),('ensemble_native','candidate')]
                for group in ('all','http_benign'):
                    mask = (np.ones(len(meta), dtype=bool) if group=='all' else
                            (meta.scheme.to_numpy() == 'http') & (y == 0))
                    for a,b in (pairs if group == 'all' else [('D','E')]):
                        nrep = 200 if smoke else 10000
                        left = metrics(y[mask], pred[a][mask])
                        right = metrics(y[mask], pred[b][mask])
                        delta = {k+'_delta': right[k]-left[k] if None not in (left[k],right[k]) else None
                                 for k in ('precision','recall','fpr')}
                        intervals.append(dict(policy='validation_frozen',cohort=cohort,group=group,left=a,right=b,replicates=nrep,seed=42,
                            **delta,**bootstrap(cohort_domains[mask],y[mask],pred[a][mask],pred[b][mask],nrep)))
                if cohort != 'validation':
                    matched = {k:s >= cap(y,s,ensemble_fp) for k,s in scores.items()}
                    matched['ensemble_native'] = native
                    for a,b in pairs:
                        left, right = metrics(y,matched[a]), metrics(y,matched[b])
                        delta = {k+'_delta': right[k]-left[k] for k in ('precision','recall','fpr')
                                 if None not in (right[k],left[k])}
                        intervals.append(dict(policy='external_matched_to_native_ensemble',
                            cohort=cohort,group='all',left=a,right=b,replicates=nrep,seed=42,**delta,
                            **bootstrap(cohort_domains,y,matched[a],matched[b],nrep)))
            if seed == 42 and cohort == 'expanded11':
                # Warm, batched, already-extracted features. Per-row amortized latency.
                k = min(1024,len(x))
                f = feature_frame(meta.url.iloc[:k])
                for name in scores:
                    if name == 'ensemble':
                        fn = lambda: legacy_predictions(old, f)
                        size = sum(p.stat().st_size for p in (ROOT/'backend/models').glob('*.pkl'))
                    elif name in SHIPPED:
                        fn = lambda: old[name].predict_proba(f)
                        filename = {'LR':'logistic_regression','SVM':'svm','XGBoost':'xgboost'}[name]
                        size = (ROOT/'backend/models'/f'{filename}_model.pkl').stat().st_size
                    elif name == 'candidate':
                        frame = x.iloc[:k]
                        fn = lambda: old[name].predict_proba(frame)
                        size = (ROOT/'backend/candidates/domain_split_xgboost.ubj').stat().st_size
                    else:
                        m, info = fitted[name]
                        frame = x.iloc[:k][info['run']['columns']]
                        fn = lambda: m.predict_proba(frame)
                        size = info['bytes']
                    fn()
                    times = []
                    for _ in range(7):
                        start = time.perf_counter_ns()
                        fn()
                        times.append((time.perf_counter_ns()-start)/k/1000)
                    latency.append(dict(model=name, batch=k, median_us_per_row=np.median(times),bytes=size,
                                  fit_seconds=fitted[name][1]['fit_seconds'] if name in fitted else None))
        print('Evaluated split',seed,flush=True)
    pd.DataFrame(rows).to_csv(out/'results'/'ablation_metrics.csv',index=False)
    pd.DataFrame(intervals).to_csv(out/'results'/'paired_intervals.csv',index=False)
    pd.DataFrame(latency).to_csv(out/'results'/'costs.csv',index=False)
