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

from common import ROOT, digest, load_data, read_json, sample_indices, write_json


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
        compact_monthly_hashes_verified=4,tree_shap_probability_additivity_atol=2e-5,
        python=platform.python_version(),platform=platform.platform(),
        packages={n:importlib.metadata.version(n) for n in ['xgboost','numpy','pandas','scipy','scikit-learn',
                                                          'tldextract','shap','matplotlib','fastapi','joblib']},
        development_notes=['The first distribution pass stopped on pandas variance dispatch. '
            'The completed pass computed variance on numeric arrays.',
            'A development smoke run reached the report stage before the renderer was available. '
            'The final runner includes report generation.']))
