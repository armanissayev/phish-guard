"""Independent evaluator entry point. Phase 3 uses only the verify and plan commands."""
import argparse
import csv
import gzip
import hashlib
import io
import re
import json
import math
import sys
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'phase3'))
from data import identity,invariant,read_json,digest,checksum,parse
from operating import apply,counts
from source_context import recover_domain
from evaluation import bootstrap
from models import legacy_predictions,original_models
from features import feature_frame
from xgboost import XGBClassifier

def power():
    z=norm.ppf(.975);power_z=norm.ppf(.8)
    rows=[]
    for name,p,width in [('overall FPR',.05,.01),('HTTP FPR',.10,.02),('HTTPS FPR',.05,.01),('recall estimation',.70,.03)]:
        rows.append((name,z*z*p*(1-p)/width**2))
    for name,margin in [('paired recall difference',.03),('recall noninferiority',.02)]:
        rows.append((name,(z+power_z)**2*.20/margin**2))
    return [dict(endpoint=n,independent_rows=math.ceil(v),cluster_adjusted_rows=math.ceil(v*1.2),
                 minimum_domains_at_two_each=math.ceil(v*1.2/2)) for n,v in rows]

# SHA-256 of the complete candidate.json committed at 387e50d, including its
# model and feature digests, calibration coefficients and every operating rule.
REGISTERED_CANDIDATE_SHA256 = '0086c210221a6d84f6726776dd638e2f69df8ee894846e2423f95604423609d4'


def verify():
    manifest = HERE/'candidate.json'
    if digest(manifest) != REGISTERED_CANDIDATE_SHA256:
        raise ValueError('Candidate manifest differs from the registered Phase 3 freeze')
    f=read_json(manifest)
    if digest(HERE/'candidate.ubj')!=f['sha256'] or digest(HERE.parent/'phase3/data.py')!=f['feature_code_sha256']:
        raise ValueError('Frozen candidate or extraction code mismatch')
    return f

def excluded():
    from training_data import training_urls
    from common import COHORTS
    from mining import PACKAGES_SHA
    import lzma
    base=HERE.parent
    reference=read_json(base/'configs/historical_sources.json')['files']
    for name,sha in reference.items():
        file=(base.parent/'backend/data'/name) if name.startswith('dataset') else base/'inputs'/name
        if digest(file)!=sha:raise ValueError('Changed exclusion input: '+name)
    def all_urls():
        for u,_ in training_urls():yield u
        for filename in ('test_url_metadata.csv.gz','phishtank.csv.gz'):
            with gzip.open(base/'inputs'/filename,'rt',newline='') as stream:
                for row in csv.DictReader(stream):yield row['url']
        for c in COHORTS:
            with gzip.open(base/'cache'/f'{c}.csv.gz','rt',newline='') as stream:
                for row in csv.DictReader(stream):yield row['url']
        for events in sorted((base/'inputs/expanded').glob('wide-events-*.csv')):
            with events.open(newline='') as stream:
                for row in csv.DictReader(stream):yield row['url']
        archive=base/'phase3/work/debian/Packages.xz'
        if digest(archive)!=PACKAGES_SHA:raise ValueError('Mining reference has changed')
        for line in lzma.open(archive,'rt',errors='replace'):
            if line.startswith('Homepage: '):yield line[10:].strip()
    result=set()
    for u in all_urls():
        try:result.add(identity(u)[1])
        except ValueError:
            domain = recover_domain(u)
            if domain:
                result.add(domain)
    return result

def registered_observations(spec, registry, directory):
    """Validate the entire registry before returning observations in the requested frames."""
    def alias(name):
        return re.sub(r'[^a-z0-9]', '', name.casefold())

    historical = {alias(name) for key, names in registry['historical_sources'].items()
                  for name in [key, *names]}
    independent = set(registry['independent_sources'])
    if any(not re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*', key) or alias(key) in historical
           for key in independent):
        raise ValueError('Invalid or historical independent source ID')
    requested = spec.get('registered_frames')
    if not isinstance(requested, dict) or not requested:
        raise ValueError('Register approved sampling frames before evaluation')
    approved_frames = registry['approved_frames']
    if requested.keys() - approved_frames.keys():
        raise ValueError('Unapproved sampling frame')
    if any(fingerprint != approved_frames[name]['sampling_frame_sha256']
           for name, fingerprint in requested.items()):
        raise ValueError('Unregistered sampling-frame fingerprint')
    record_id = ['source', 'source_record']
    columns = [*record_id, 'url', 'observed_at']
    inventories = []
    prior_hashes = set(read_json(HERE.parent/'configs/historical_sources.json')['files'].values())
    for frame_id, entry in approved_frames.items():
        if not re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*',frame_id):
            raise ValueError('Unapproved sampling frame')
        fingerprint = entry['sampling_frame_sha256']
        if (not isinstance(fingerprint, str) or not re.fullmatch(r'[0-9a-f]{64}', fingerprint)
                or fingerprint in prior_hashes):
            raise ValueError('Unregistered or previously used sampling-frame fingerprint')
        origins = entry['upstream_source_ids']
        if (not isinstance(origins, list) or not origins or not set(origins) <= independent
                or entry['source_id'] not in independent):
            raise ValueError('Sampling frame lacks independently registered provenance')
        path = directory / (frame_id + '.csv')
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != fingerprint:
            raise ValueError('Sampling-frame bytes differ from the approved registry')
        inventory = pd.read_csv(io.BytesIO(raw), engine='python', dtype=str, usecols=columns, keep_default_na=False)
        ids = inventory.source_record
        if (not inventory.source.eq(entry['source_id']).all() or ids.eq('').any()
                or not ids.str.strip().eq(ids).all() or ids.duplicated().any()
                or inventory.url.str.strip().eq('').any()):
            raise ValueError('Invalid source records in approved sampling frame')
        inventories.append(inventory.assign(sampling_frame_id=frame_id,
                                            observed_at=observation_times(inventory.observed_at)))
    approved = pd.concat(inventories, ignore_index=True)
    if approved[columns].drop_duplicates().duplicated(record_id).any():
        raise ValueError('Conflicting approved observations for one source record across frames')
    return approved.loc[approved.sampling_frame_id.isin(requested)]


def observation_times(values):
    # Preserve the entire instant, including subsecond precision and the offset.
    pattern = r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,9})?(?:Z|[+-]\d{2}:\d{2})'
    if not values.astype('string').str.fullmatch(pattern).fillna(False).all():
        raise ValueError('Expected a time and UTC offset in each observation timestamp')
    return pd.to_datetime(values, format='ISO8601', utc=True, errors='raise')


def verify_frame_membership(frame, observations):
    if 'sampling_frame_id' not in frame:
        raise ValueError('Packet must identify a registered sampling frame for every row')
    if frame.duplicated(['source', 'source_record']).any():
        raise ValueError('Source record used more than once in packet')
    # Compare the original URL spelling: canonical aliases can yield different features.
    fields = ['sampling_frame_id', 'source', 'source_record', 'url', 'observed_at']
    packet = frame.assign(observed_at=observation_times(frame.observed_at))
    if not pd.MultiIndex.from_frame(packet[fields]).isin(pd.MultiIndex.from_frame(observations[fields])).all():
        raise ValueError('Packet URL, observation time or source record differs from its approved frame')


def verify_packet(frame,cutoff,blocked,end=None):
    required={'url','y','observed_at','label_quality','source','source_record','sampling_weight'}
    if not required<=set(frame):raise ValueError('Incomplete evaluator packet')
    if not set(frame.y)<= {0,1} or frame.y.isna().any():raise ValueError('Unsupported label')
    if frame[list(required)].isna().any().any() or not (frame.sampling_weight==1).all():raise ValueError('Missing provenance or unequal inclusion weights')
    dates=observation_times(frame.observed_at)
    if (dates.dt.date<cutoff).any():raise ValueError('Temporal overlap')
    if end is not None and (end < cutoff or (dates.dt.date>end).any()):
        raise ValueError('Observation after registered window')
    if not (frame.label_quality=='adjudicated').all():raise ValueError('Unadjudicated reference label')
    keys,domains,schemes=zip(*(identity(u) for u in frame.url))
    if set(domains)&blocked or len(set(keys))!=len(keys):raise ValueError('Domain or normalized URL overlap')
    if max(pd.Series(domains).value_counts())>2:raise ValueError('Domain cap exceeded')
    return frame.assign(key=keys,domain=domains,scheme=schemes)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['verify','plan','exclusion-manifest','evaluate'])
    p.add_argument('--packet',type=Path);p.add_argument('--manifest',type=Path)
    args=p.parse_args();f=verify()
    if args.action=='verify':print(f['sha256']);return
    if args.action=='plan':print(json.dumps(power(),indent=2));return
    if args.action=='exclusion-manifest':
        domains=excluded()
        print(json.dumps(dict(count=len(domains),ordered_domain_sha256=checksum(sorted(domains))),indent=2))
        return
    if not args.packet or not args.manifest:p.error('A custodian packet and preregistered manifest are required')
    spec=read_json(args.manifest)
    if digest(args.packet)!=spec['packet_sha256']:raise ValueError('Packet fingerprint mismatch')
    observations = registered_observations(spec, read_json(HERE/'source_registry.json'), args.manifest.parent/'frames')
    start=max(date(2027,1,1),date.fromisoformat(spec['registered_start']))
    blocked=excluded()
    if checksum(sorted(blocked))!=read_json(HERE/'exclusions.json')['ordered_domain_sha256']:
        raise ValueError('Exclusion inventory differs from registered version')
    packet = pd.read_csv(args.packet,engine='python',keep_default_na=False,
                         dtype={'url':str,'observed_at':str,'source_record':str,'source':str,'sampling_frame_id':str})
    d=verify_packet(packet,start,blocked,date.fromisoformat(spec['registered_end']))
    verify_frame_membership(d, observations)
    benign=d[d.y==0]
    if not set(benign.scheme)<={'http','https'}:raise ValueError('Unregistered negative scheme')
    for scheme,quota in [('http',1038),('https',2190)]:
        sub=benign[benign.scheme==scheme];parts=[parse(u)[0] for u in sub.url]
        homes=sum(p.path in ('','/') and not p.query for p in parts)
        deep=sum(len([s for s in p.path.split('/') if s])>=2 for p in parts)
        if len(sub)!=quota or homes!=quota//2 or deep<math.ceil(quota/3):
            raise ValueError('Benign quota or structural allocation mismatch')
    if d.y.sum()!=4710:raise ValueError('Phishing sample does not match registered design')
    minimum=power()
    required_counts=[(d.y==0).sum(),((d.y==0)&(d.scheme=='http')).sum(),((d.y==0)&(d.scheme=='https')).sum(),(d.y==1).sum(),(d.y==1).sum(),(d.y==1).sum()]
    if any(n<r['cluster_adjusted_rows'] for n,r in zip(required_counts,minimum)):raise ValueError('Insufficient primary sample')
    m=XGBClassifier(n_jobs=3);m.load_model(HERE/'candidate.ubj')
    s=apply(m.predict_proba(np.array([invariant(u) for u in d.url],dtype='float32'))[:,1],f['calibration'],f['parameters'])
    old,_=original_models();_,dec,_=legacy_predictions(old,feature_frame(d.url));native=dec['ensemble']
    outputs=[]
    for rule in f['cutoffs']:
        a=s>=rule['t']
        for group,mask in [('all',np.ones(len(d),bool)),('http',d.scheme=='http'),('https',d.scheme=='https')]:
            sub=d[mask]
            outputs.append(dict(budget=rule['budget'],group=group,candidate=counts(sub,s[mask],rule['t']),
                ensemble=counts(sub,native[mask],.5),paired=bootstrap(sub.domain,sub.y.to_numpy(),native[mask],a[mask],10000,42)))
    print(json.dumps(outputs,indent=2,default=float))
if __name__=='__main__':main()
