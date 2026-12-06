"""Independent evaluator entry point. Phase 3 uses only the verify and plan commands."""
import argparse
import csv
import gzip
import hashlib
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

def verify():
    f=read_json(HERE/'candidate.json')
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
        except ValueError:continue
    return result

def verify_packet(frame,cutoff,blocked):
    required={'url','y','observed_at','label_quality','source','source_record','sampling_weight'}
    if not required<=set(frame):raise ValueError('Incomplete evaluator packet')
    if not set(frame.y)<= {0,1} or frame.y.isna().any():raise ValueError('Unsupported label')
    if frame[list(required)].isna().any().any() or not (frame.sampling_weight==1).all():raise ValueError('Missing provenance or unequal inclusion weights')
    dates=pd.to_datetime(frame.observed_at,utc=True,errors='raise')
    if (dates.dt.date<cutoff).any():raise ValueError('Temporal overlap')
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
    sources=set(spec['registered_sources'])
    previous={'dataset1','dataset2','dataset3','dataset4','phreshphish','phishtank','tranco','commoncrawl','debian'}
    if not sources or {str(s).strip().lower() for s in sources}&previous:
        raise ValueError('Registry must identify independently acquired sources')
    start=max(date(2027,1,1),date.fromisoformat(spec['registered_start']))
    blocked=excluded()
    if checksum(sorted(blocked))!=read_json(HERE/'exclusions.json')['ordered_domain_sha256']:
        raise ValueError('Exclusion inventory differs from registered version')
    d=verify_packet(pd.read_csv(args.packet),start,blocked)
    if not set(d.source)<=sources:raise ValueError('Unregistered acquisition source')
    if (pd.to_datetime(d.observed_at,utc=True).dt.date>date.fromisoformat(spec['registered_end'])).any():
        raise ValueError('Observation after registered window')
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
