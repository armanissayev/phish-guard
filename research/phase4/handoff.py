"""Public interface between the private custodian and the frozen evaluator."""
import hashlib
import io
import json
import re
import subprocess
from functools import lru_cache

import pandas as pd

from frozen import HERE, registration
from common import digest
from inventory import isolation_identity
from statistics4 import SPEC

NAMESPACE = 'phishguard-phase4-custody-v1'
COLUMNS = ['url', 'y', 'source', 'utc_month', 'first_label', 'second_label']
BINARY = ('verified_phishing', 'adjudicated_benign')


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def locked(path, expected):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, 'Digest mismatch: ' + path.name)
    return data


@lru_cache(maxsize=8192)
def instant(value):
    return registration.observation_times(pd.Series([value])).iloc[0]


def principal(value):
    return isinstance(value, str) and re.fullmatch(r'[a-z0-9][a-z0-9.@_+-]*', value) is not None


def packet_bytes(frame):
    public = frame.assign(utc_month=pd.to_datetime(frame.observed_at, format='ISO8601', utc=True).dt.strftime('%Y-%m'))
    for col in ('first_label', 'second_label'):
        public[col] = public[col].where(public[col].isin(BINARY), '')
    return public[COLUMNS].to_csv(index=False, lineterminator='\n').encode()


def verify_signature(data, signature, signers, custodian):
    require(principal(custodian), 'Invalid signing principal')
    check = subprocess.run(['ssh-keygen', '-Y', 'verify', '-f', str(signers), '-I', custodian,
                            '-n', NAMESPACE, '-s', str(signature)], input=data, capture_output=True)
    require(check.returncode == 0, 'Invalid custody signature or unauthorized signer')


def read_handoff(directory, seal_sha, plan_sha, registry_sha, now, signers, custodian):
    data = locked(directory / 'seal.json', seal_sha)
    # The authority supplies both the principal and allowed public keys out of band.
    verify_signature(data, directory / 'seal.sig', signers, custodian)
    seal = json.loads(data)
    require(seal['format'] == NAMESPACE and seal['custodian'] == custodian and
            seal['signers_sha256'] == digest(signers), 'Unknown custody authority')
    require(seal['plan_sha256'] == plan_sha and seal['registry_sha256'] == registry_sha,
            'Handoff differs from registered plan or registry')
    require(seal['model_manifest_sha256'] == digest(HERE / 'FROZEN_MODEL_MANIFEST.json'),
            'Unregistered model release')
    require(instant(seal['sealed_at']) <= now, 'Future custody seal')
    raw = locked(directory / 'packet.csv', seal['packet_sha256'])
    frame = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)
    require(list(frame.columns) == COLUMNS and len(frame) == seal['summary']['sampling']['selected'],
            'Unexpected scoring packet')
    require(frame.y.isin(['0', '1']).all() and frame.utc_month.str.fullmatch(r'[0-9]{4}-(0[1-9]|1[0-2])').all()
            and all(frame[col].isin([*BINARY, '']).all() for col in ('first_label', 'second_label')),
            'Invalid scoring fields')
    frame['y'] = frame.y.astype(int)
    frame['sampling_weight'] = 1
    frame['key'], frame['domain'], frame['scheme'] = zip(*(isolation_identity(u) for u in frame.url))
    require(frame.key.is_unique and frame.domain.value_counts().max() <= SPEC['max_rows_per_domain'],
            'Duplicate key or domain cap exceeded in scoring packet')
    negatives = frame.loc[frame.y == 0, 'scheme'].value_counts().to_dict()
    quotas = SPEC['quotas']
    require(frame.y.sum() == quotas['phishing'] and negatives == {s: quotas[s] for s in ('http','https')},
            'Scoring packet does not meet registered quotas')
    return frame, seal
