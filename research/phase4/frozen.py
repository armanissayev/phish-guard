"""Load only the two registered configurations. No training interface."""
from pathlib import Path
import time
import importlib.metadata
import platform

import numpy as np
from xgboost import XGBClassifier

import evaluate as registration
from common import ROOT, SHIPPED, digest, read_json
from data import invariant
from features import feature_frame
from models import legacy_predictions
from operating import apply
from predict import load_models

HERE = Path(__file__).resolve().parent


def verify_files(manifest):
    for relative, expected in manifest['sha256'].items():
        if digest(ROOT/relative) != expected:
            raise ValueError('Changed frozen input: '+relative)
    if platform.python_version() != manifest['python']:
        raise ValueError('Python version differs from the verified release')
    for name, version in manifest['dependencies'].items():
        if importlib.metadata.version(name) != version:
            raise ValueError('Dependency version mismatch: '+name)
    return registration.verify()


def load():
    config = registration.verify()
    candidate = XGBClassifier(n_jobs=3)
    candidate.load_model(HERE/'candidate.ubj')
    return config, candidate, dict(zip(SHIPPED, load_models(), strict=True))


def predict(urls, bundle):
    config, candidate, ensemble = bundle
    start = time.perf_counter()
    inv = np.array([invariant(u) for u in urls], dtype='float32')
    split = time.perf_counter()
    raw = candidate.predict_proba(inv)[:,1]
    probability = apply(raw, config['calibration'], config['parameters'])
    mid = time.perf_counter()
    features = feature_frame(urls)
    extracted = time.perf_counter()
    native, decisions, winners = legacy_predictions(ensemble, features)
    end = time.perf_counter()
    timing = dict(candidate_extract_s=split-start, candidate_predict_s=mid-split,
                  ensemble_extract_s=extracted-mid, ensemble_predict_s=end-extracted)
    return probability, native['ensemble'], decisions['ensemble'], winners, timing
