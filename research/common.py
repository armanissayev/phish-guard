"""Shared definitions for offline Phase 2 experiments."""
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))
from features import FEATURE_COLUMNS, CANDIDATE_FEATURE_COLUMNS
from training_data import domain_split, registrable_domain, url_parts

LEGACY = list(FEATURE_COLUMNS)
EXTENDED = list(CANDIDATE_FEATURE_COLUMNS)
SHIPPED = ['XGBoost', 'SVM', 'LR']
HISTORICAL = SHIPPED + ['ensemble', 'candidate']
COHORTS = ['phresh', 'pilot10', 'pilot11', 'expanded10', 'expanded11']
BUDGETS = (.01, .05, .10)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fingerprint(value):
    return hashlib.sha256(value.encode()).hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.part')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False, default=lambda x: x.item()) + '\n')
    os.replace(temp, path)


def read_json(path):
    return json.loads(path.read_text())


def separated(a, b):
    if not set(a).isdisjoint(b):
        raise ValueError('Domain overlap detected')


def split(groups, seed):
    if seed == 42:
        train, val = domain_split(groups)
    else:
        splitter = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed)
        train, val = next(splitter.split(groups, groups=groups))
    separated(groups[train], groups[val])
    return train, val


def isolation_domain(url, recorded):
    """Use the web authority for backslash-form URLs without changing the scored string."""
    if '\\' not in url:
        return recorded
    spelling = url.strip().replace('\\', '/')
    if spelling.startswith('/'):
        spelling = '//' + spelling.lstrip('/')
    spelling = re.sub(r'^(https?:)/*', r'\1//', spelling, flags=re.IGNORECASE)
    try:
        _, host = url_parts(spelling)
    except ValueError:
        return recorded
    return registrable_domain(host)


def isolation_groups(urls, recorded):
    return np.fromiter((isolation_domain(u, d) for u, d in zip(urls, recorded, strict=True)),
                       dtype=object)


def ablation_split(recorded, canonical, seed):
    # Seed 42 is also the exact historical fit, including its domain weights.
    groups = recorded if seed == 42 else canonical
    train, validation = split(groups, seed)
    separated(canonical[train], canonical[validation])
    return train, validation, groups


def indices_digest(indices):
    return hashlib.sha256(indices.astype('<i8').tobytes()).hexdigest()


def load_data(out, name):
    """Only read local, self-generated CSV/NumPy caches."""
    meta = pd.read_csv(out/'cache'/f'{name}.csv.gz', keep_default_na=False,
                       dtype={'domain': 'category', 'scheme': 'category', 'shape': 'category'})
    matrix = np.load(out/'cache'/f'{name}.npy', mmap_mode='r')
    return meta, pd.DataFrame(matrix, columns=EXTENDED)


def population(meta):
    return dict(rows=len(meta), domains=meta.domain.nunique(), phishing=int(meta.y.sum()),
                benign=int((meta.y == 0).sum()))


def sample_indices(n, cap, seed=42):
    return np.sort(np.random.default_rng(seed).choice(n, min(n, cap), replace=False))
