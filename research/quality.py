"""Check the selected output directory and preserve machine-readable evidence."""
import importlib.metadata
import io
import os
import platform
import subprocess
import sys
import unittest

import numpy as np
import pandas as pd

from common import (BUDGETS, COHORTS, ROOT, ablation_split, digest, indices_digest, isolation_groups,
                    load_data, read_json, sample_indices, write_json)
from models import freeze, metrics


def verify_operating_points(out, manifest):
    pool, _ = load_data(out, 'pool')
    recorded = pool.domain.to_numpy()
    canonical = isolation_groups(pool.url, recorded)
    labels = {c: pd.read_csv(out/'cache'/f'{c}.csv.gz', usecols=['y']).y.to_numpy() for c in COHORTS}
    table = pd.read_csv(out/'results/ablation_metrics.csv', float_precision='round_trip')
    primary = table.query("group=='all' and policy=='validation_frozen'")
    cutoffs = matrices = 0
    for seed, rows in primary.groupby('seed'):
        train, validation, _ = ablation_split(recorded, canonical, seed)
        for side, indices in [('train', train), ('validation', validation)]:
            assert indices_digest(indices) == manifest['splits'][f'{seed}/{side}']['indices_sha256']
        saved = read_json(out/'ablation'/f'thresholds-{seed}.json')
        validation_scores = pd.read_pickle(out/'cache'/f'scores-{seed}-validation.pkl')
        validation_labels = pool.y.to_numpy()[validation]
        for name, thresholds in saved.items():
            for budget in BUDGETS:
                cutoff = freeze(validation_labels, validation_scores[name].to_numpy(), budget)
                assert thresholds[str(budget)] == cutoff
                cutoffs += 1
        for cohort, y in labels.items():
            scores = pd.read_pickle(out/'cache'/f'scores-{seed}-{cohort}.pkl')
            external = rows[rows.cohort == cohort].set_index(['model','validation_fpr_budget'])
            assert len(external) == len(saved)*len(BUDGETS)
            for name, thresholds in saved.items():
                for budget in BUDGETS:
                    cutoff = thresholds[str(budget)]
                    row = external.loc[(name, budget), :]
                    assert row.threshold == cutoff
                    counts = metrics(y, scores[name].to_numpy() >= cutoff)
                    assert all(row[k] == counts[k] for k in ('tp','fp','tn','fn'))
                    matrices += 1
    return cutoffs, matrices


def verify(out):
    os.environ['PHISHGUARD_RESEARCH_OUT'] = str(out)
    suite = unittest.defaultTestLoader.discover(str(ROOT/'research/tests'))
    stream = io.StringIO()
    outcome = unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    print(stream.getvalue(),flush=True)
    if not outcome.wasSuccessful() or outcome.skipped:
        raise ValueError('Phase 2 checks failed or were skipped')
    backend_test = subprocess.run([sys.executable,'-B',str(ROOT/'backend/test_predict.py')],
                                  check=True,capture_output=True,text=True)
    assert 'Test completed successfully!' in backend_test.stdout
    reference = read_json(ROOT/'research/configs/historical_sources.json')
    artifacts = list((out/'artifacts').glob('*.json'))
    evaluated = pd.read_csv(out/'results/ablation_metrics.csv')['seed'].unique()
    assert all((out/'artifacts'/f'{name}-{int(seed)}.ubj').exists() for seed in evaluated for name in 'ABCDE')
    for path in artifacts:
        assert digest(path.with_suffix('.ubj')) == read_json(path)['sha256']
    manifest = read_json(out/'reproducibility/manifest.json')
    cutoffs, matrices = verify_operating_points(out, manifest)
    for name,sha in reference['monthly_cohort_hashes'].items():
        assert manifest['cohorts'][name]['historical_cohort_sha256'] == sha
    # Direct parity against the production entry point on a representative benchmark sample.
    from predict import predict_urls
    meta,_ = load_data(out,'phresh')
    ids = sample_indices(len(meta),256)
    api = predict_urls(meta.url.iloc[ids].tolist())
    saved = pd.read_pickle(out/'cache/historical-phresh.pkl').iloc[ids]
    assert np.array_equal(saved.pred_ensemble,[r['prediction']=='phishing' for r in api])
    assert np.array_equal(saved.winner,[['XGBoost','SVM','Logistic Regression'].index(r['best_model']) for r in api])
    local = pd.read_csv(out/'interpretability/local_errors.csv')
    for _,g in local.groupby(['model','error','id']):
        logit = g.base_log_odds.iloc[0]+g.contribution.sum()
        np.testing.assert_allclose(1/(1+np.exp(-logit)), g.score.iloc[0], atol=2e-5)
    summary = (f'{outcome.testsRun} automated tests passed. The existing backend prediction check passed. '
               f'All {len(ids)} sampled ensemble verdicts and winning components agreed with the production entry point.')
    write_json(out/'reproducibility/qa.json',dict(summary=summary, tests=outcome.testsRun, failures=0,
        errors=0, skipped=0, production_parity_urls=len(ids),checked_model_files=len(artifacts),
        compact_monthly_hashes_verified=4, validation_cutoffs_recomputed=cutoffs,
        external_confusion_matrices_recomputed=matrices, tree_shap_probability_additivity_atol=2e-5,
        python=platform.python_version(),platform=platform.platform(),
        packages={n:importlib.metadata.version(n) for n in ['xgboost','numpy','pandas','scipy','scikit-learn',
                                                          'tldextract','shap','matplotlib','fastapi','joblib']},
        development_notes=['The first distribution pass stopped on pandas variance dispatch. '
            'The completed pass computed variance on numeric arrays.',
            'A development smoke run reached the report stage before the renderer was available. '
            'The final runner includes report generation.']))
