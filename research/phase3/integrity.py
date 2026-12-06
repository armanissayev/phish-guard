"""Validate local caches and benchmark provenance without allowing future inputs."""
import hashlib
import json
import numpy as np
from data import HERE,digest,read_json,write_json
from common import COHORTS

def cached_inputs(out,record=False):
    files=['pool.pkl','domain_sources.pkl','lex.npy','inv.npy']
    path=out/'results/cache_hashes.json'
    measured={f:digest(out/'work'/f) for f in files}
    if record:write_json(path,measured)
    elif measured!=read_json(path):raise ValueError('Prepared input cache differs from manifest')
    source=read_json(out/'results/population.json')
    if out.name=='smoke' and (source.get('pool_sha256') != measured['pool.pkl']
                              or 'global_conflict_keys_sha256' not in source):
        raise ValueError('Smoke pool predates global conflict screening. Rebuild with all --smoke --seeds 42.')
    for file,sha in source['source_hashes'].items():
        if digest(HERE.parents[1]/'backend/data'/file)!=sha:raise ValueError('Source bytes changed')

def benchmark_identity(name,df):
    if name not in COHORTS:raise ValueError('Unregistered development cohort')
    h=hashlib.sha256()
    for u,d,y in df[['url','domain','y']].itertuples(index=False,name=None):
        h.update((json.dumps([u,'phishing' if y else 'legitimate',d],ensure_ascii=True)+'\n').encode())
    expected=read_json(HERE.parent/'reproducibility/manifest.json')['cohorts'][name]['ordered_membership_sha256']
    if h.hexdigest()!=expected:raise ValueError('Development cohort membership or labels changed')
