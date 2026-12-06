import numpy as np
import pandas as pd

from common import COHORTS, ROOT, SHIPPED, load_data, read_json, split, write_json
from models import cap, historical_scores, metrics, original_models

# Independent acceptance criteria transcribed from REPORT.md Tables 2, 7, 8 and validation.
# Ordered as TP, FP, TN, FN. All measured metrics below are calculated from predictions.
REFERENCE = {
    'validation/candidate/saved': [83710, 7078, 134530, 15544],
    'phresh/ensemble/native': [26690, 5021, 47437, 16821],
    'phresh/candidate/saved': [33359, 12964, 39494, 10152],
    'phresh/candidate/matched': [23942, 5021, 47437, 19569],
    'phresh/XGBoost/matched': [28880, 4812, 47646, 14631],
    'phresh/SVM/matched': [17936, 5021, 47437, 25575],
    'phresh/LR/matched': [17887, 5021, 47437, 25624],
    'pilot10/ensemble/native': [181,9,65,144], 'pilot10/XGBoost/october': [177,9,65,148],
    'pilot11/ensemble/native': [760,12,48,505], 'pilot11/XGBoost/october': [750,10,50,515],
    'pilot11/XGBoost/matched': [879,12,48,386],
    'expanded10/ensemble/native': [181,705,1400,144], 'expanded10/XGBoost/october': [182,703,1402,143],
    'expanded11/ensemble/native': [760,693,1412,505], 'expanded11/XGBoost/pilot_cutoff': [750,664,1441,515],
    'expanded11/XGBoost/october': [777,682,1423,488], 'expanded11/XGBoost/matched': [779,693,1412,486]
}


def audit(out):
    models, stored = original_models()
    results, october = {}, {}
    for cohort in ['validation', *COHORTS]:
        meta, x = load_data(out, 'pool' if cohort == 'validation' else cohort)
        if cohort == 'validation':
            _, val = split(meta.domain.to_numpy(), 42)
            meta, x = meta.iloc[val], x.iloc[val]
        y = meta.y.to_numpy()
        scores = historical_scores(models, meta, x, stored)
        scores.to_pickle(out/'cache'/f'historical-{cohort}.pkl')
        def record(name, rule, threshold=None):
            s = scores[name].to_numpy()
            decision = scores['pred_' + name] if threshold is None else s >= threshold
            m = metrics(y, decision, s)
            key = '/'.join([cohort, name, rule])
            reference = REFERENCE.get(key)
            actual = [m[k] for k in ('tp','fp','tn','fn')]
            results[key] = dict(threshold=threshold, **m, reference_counts=reference,
                                exact_match=(actual == reference) if reference else None)
            return m
        if cohort == 'validation':
            record('candidate', 'saved', stored)
            continue
        budget = record('ensemble', 'native')['fp']
        if cohort == 'phresh':
            record('candidate', 'saved', stored)
            for name in ['candidate', *SHIPPED]:
                record(name, 'matched', cap(y, scores[name].to_numpy(), budget))
        else:
            name = 'XGBoost'
            design = cohort[:-2]
            threshold = cap(y, scores[name].to_numpy(), budget)
            if cohort.endswith('10'):
                october[design] = threshold
            record(name, 'october', october[design])
            if cohort.endswith('11'):
                record(name, 'matched', threshold)
            if cohort == 'expanded11':
                record(name, 'pilot_cutoff', october['pilot'])
    write_json(out/'results'/'baseline_metrics.json', results)
    print('Historical count matrices matched', sum(r['exact_match'] is True for r in results.values()),
          '/', len(REFERENCE), flush=True)
