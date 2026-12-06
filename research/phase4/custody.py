"""Offline custodian intake, blinded review, reproducible sample and sealing."""
import argparse
import hashlib
import io
import json
import math
import re
from collections import Counter
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate as reg
from common import digest, read_json
from data import identity, parse
from frozen import HERE, verify_files
from inventory import token, verified_inventory
from statistics4 import SPEC

ID=['source','source_record']
LABELS=['verified_phishing','adjudicated_benign','presumed_benign','uncertain','conflicting','invalid']
PACKET=['url','y','observed_at','source','sampling_frame_id','source_record','label_quality','sampling_weight']


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def locked(path,expected):
    data=path.read_bytes()
    require(hashlib.sha256(data).hexdigest()==expected,'Digest mismatch: '+path.name)
    return data


@lru_cache(maxsize=8192)
def instant(value):
    return reg.observation_times(pd.Series([value])).iloc[0]


def configuration(directory,plan_sha,registry_sha,now):
    plan=json.loads(locked(directory/'plan.json',plan_sha))
    registry=json.loads(locked(directory/'registry.json',registry_sha))
    registered=read_json(HERE/'source_registry.json')
    require(registry['historical_sources']==registered['historical_sources'],'Historical lineage registry changed')
    require(plan['study']=='phishguard-phase4' and plan['sampling_sha256']==digest(HERE/'sampling.json'),'Unknown design')
    require(plan['model_manifest_sha256']==digest(HERE/'FROZEN_MODEL_MANIFEST.json'),'Unknown model release')
    verify_files(read_json(HERE/'FROZEN_MODEL_MANIFEST.json'))
    require(plan['custodian'].strip() and plan['authorization_ref'].strip() and plan['version'].strip(),'Missing custody')
    start,end=map(date.fromisoformat,[plan['registered_start'],plan['registered_end']])
    require(date(2027,1,1)<=start<=end and instant(plan['authorized_at']).date()<start,'Unregistered window')
    require(end<now.date(),'Observation window has not closed')
    require(set(plan['frame_ids'])==set(plan['source_releases']) and set(plan['frame_ids'])<=set(registry['approved_frames']),
            'Wrong frame versions')
    for name,release in plan['source_releases'].items():
        require(all(isinstance(release.get(k), str) and release[k].strip()
                    for k in ['source_id','release','rights','acquisition','lineage_evidence']),
                'Incomplete source provenance')
        entry=registry['approved_frames'][name]
        require(release['source_id']==entry['source_id'] and set(release['upstream_source_ids'])==set(entry['upstream_source_ids']),
                'Source provenance differs from preregistration')
    spec={'registered_frames':{name:registry['approved_frames'][name]['sampling_frame_sha256'] for name in plan['frame_ids']}}
    frame=reg.registered_observations(spec,registry,directory/'frames')
    frame['observed_at']=frame.observed_at.map(lambda t:t.isoformat())
    return plan,frame


def eligible(frame,plan,inventory):
    raw,keys,domains=inventory
    unique=frame.sort_values('sampling_frame_id').drop_duplicates(ID)
    start,end=date.fromisoformat(plan['registered_start']),date.fromisoformat(plan['registered_end'])
    counts=Counter(inventory_rows=len(frame),overlapping_source_records=len(frame)-len(unique))
    eligible_rows=[]
    for row in unique.to_dict('records'):
        try:
            k,d,s=identity(row['url'])
        except ValueError:
            counts['invalid']+=1
            continue
        overlaps=(token(row['url']) in raw,token(k) in keys,d in domains)
        for name,match in zip(['exact','normalized','domain'],overlaps):
            counts[name+'_matches']+=int(match)
        if not start<=instant(row['observed_at']).date()<=end:
            counts['removed_time']+=1
        elif any(overlaps):
            counts['removed_historical']+=1
        else:
            eligible_rows.append(dict(row,key=k,domain=d,scheme=s))
    counts['eligible_observations']=len(eligible_rows)
    return pd.DataFrame(eligible_rows,columns=[*unique.columns,'key','domain','scheme']),dict(counts)


def adjudicate(frame,reviews,directory,plan,registry_locked_at,now):
    require(not reviews.duplicated(ID+['role']).any(),'Duplicate reviewer role')
    require(set(reviews.role)<=set(['first','second','arbiter']) and set(reviews.label)<=set(LABELS),'Invalid review')
    require(set(map(tuple,reviews[ID].values))==set(map(tuple,frame[ID].values)),'Review coverage mismatch')
    assignments=plan['reviewers']
    require(set(assignments)=={'first','second','arbiter'} and len(set(assignments.values()))==3 and
            all(v.strip() for v in assignments.values()) and plan['custodian'] not in assignments.values(),'Reviewer separation')
    lookup=frame.set_index(ID)
    accepted=[];pairs=[];outcomes=Counter()
    for record,group in reviews.groupby(ID,sort=True):
        obs=lookup.loc[record].to_dict()
        group=group.set_index('role')
        require({'first','second'}<=set(group.index),'Two reviews required')
        for role,r in group.iterrows():
            require(r.reviewer==assignments[role] and r.blinded=='yes','Reviewer assignment or blinding absent')
            reviewed=instant(r.reviewed_at)
            require(registry_locked_at < reviewed <= now and instant(obs['observed_at']) <= reviewed,
                    'Invalid review chronology')
            require(r.confidence in {'low','medium','high'} and r.rationale.strip(),
                    'Missing reviewer confidence or rationale')
            if r.evidence_at or r.label in LABELS[:2]:
                require(instant(obs['observed_at'])<=instant(r.evidence_at)<=reviewed,'Invalid evidence chronology')
            if r.label in LABELS[:2]:
                refs=[r.archive_sha256,r.corroboration_sha256]
                require(len(set(refs))==2 and r.rationale.strip(),'Independent corroboration missing')
                for ref in refs:
                    require(bool(re.fullmatch('[0-9a-f]{64}',ref)), 'Invalid evidence reference')
                    locked(directory/'evidence'/ref,ref)
        a,b=group.loc['first','label'],group.loc['second','label']
        pairs.append((a,b))
        if a==b:
            require('arbiter' not in group.index,'Unexpected override of agreed label')
            final=a
        else:
            require('arbiter' in group.index,'Unresolved disagreement')
            require(instant(group.loc['arbiter','reviewed_at'])>=max(instant(group.loc[r,'reviewed_at']) for r in ('first','second')),
                    'Resolution precedes reviews')
            final=group.loc['arbiter','label']
        outcomes[final]+=1
        if final in LABELS[:2]:
            accepted.append(dict(obs,source=record[0],source_record=record[1],y=int(final==LABELS[0]),
                                 first_label=a,second_label=b,label_quality='adjudicated',sampling_weight=1))
    n=len(pairs)
    agree=sum(a==b for a,b in pairs)
    left,right=Counter(a for a,_ in pairs),Counter(b for _,b in pairs)
    expected=sum(left[k]*right[k] for k in LABELS)/(n*n) if n else None
    kappa=(agree/n-expected)/(1-expected) if n and expected<1 else None
    return pd.DataFrame(accepted),dict(reviewed=n,agreement_n=agree,agreement=agree/n if n else None,kappa=kappa,
                                      disagreements=n-agree,final_categories=dict(outcomes))


def hash_order(value):
    return token(json.dumps([SPEC['seed'],value],separators=(',',':'),ensure_ascii=False))


def sample(frame,quotas):
    require(len(frame)>0,'No adjudicated observations')
    conflict=frame.groupby('key').y.transform('nunique')>1
    multi=int((frame.groupby('key').source.nunique()>1).sum())
    clean=frame.loc[~conflict].sort_values(ID).drop_duplicates('key').copy()
    clean['domain_order']=clean.domain.map(hash_order)
    clean['url_order']=clean.key.map(hash_order)
    clean=clean.sort_values(['domain_order','url_order','key'])
    positive=clean[clean.y==1].scheme.value_counts()
    require(positive.sum()>=quotas['phishing'],
            f"Verified phishing short by {quotas['phishing'] - positive.sum()} observations before applying domain cap")
    ideal=quotas['phishing']*positive/positive.sum()
    target={k:math.floor(v) for k,v in ideal.items()}
    for k in sorted(target,key=lambda k:(-(ideal[k]-target[k]),k))[:quotas['phishing']-sum(target.values())]:
        target[k]+=1
    capacity=Counter();chosen=set()
    def take(mask,n,stratum):
        left=n
        for row in clean.loc[mask].itertuples():
            if left==0: break
            if row.key not in chosen and capacity[row.domain]<SPEC['max_rows_per_domain']:
                chosen.add(row.key);capacity[row.domain]+=1;left-=1
        require(left==0,f'{stratum} short by {left} of {n} observations after applying domain cap')
    paths=[parse(u)[0] for u in clean.url]
    home=np.array([p.path in ('','/') and not p.query for p in paths])
    deep=np.array([len([s for s in p.path.split('/') if s])>=2 for p in paths])
    for scheme in ('http','https'):
        mask=(clean.y==0)&(clean.scheme==scheme)
        n=quotas[scheme];minimum=math.ceil(n/3)
        take(mask&home,n//2,scheme+' benign homepage')
        take(mask&deep,minimum,scheme+' benign deep path')
        take(mask&~home,n-n//2-minimum,scheme+' benign remaining non-home')
    for scheme,n in sorted(target.items()):
        take((clean.y==1)&(clean.scheme==scheme),n,scheme+' verified phishing')
    return clean[clean.key.isin(chosen)].reset_index(drop=True),dict(conflicting_keys=frame.loc[conflict,'key'].nunique(),
        conflicting_rows=int(conflict.sum()),duplicate_same_label_rows=int((~conflict).sum()-len(clean)),
        multisource_keys=multi,eligible_unique=len(clean),selected=len(chosen),phishing_scheme_quota=target)


def prepare(directory,plan_sha,registry_sha,now,review=False):
    plan,frame=configuration(directory,plan_sha,registry_sha,now)
    frame,counts=eligible(frame,plan,verified_inventory())
    if not review: return frame,counts
    receipt=read_json(directory/'registry_receipt.json')
    registry_time=instant(json.loads(locked(directory/'registry.json',registry_sha))['locked_at'])
    require(receipt['registry_sha256']==registry_sha and receipt['external_deposit_ref'].strip(),
            'Missing registry deposit reference')
    require(registry_time<=now and registry_time>=instant(plan['authorized_at']) and
            (frame.empty or registry_time>=pd.to_datetime(frame.observed_at,format='ISO8601',utc=True).max()),'Invalid registry lock')
    reviews=pd.read_csv(directory/'reviews.csv',dtype=str,keep_default_na=False)
    accepted,quality=adjudicate(frame,reviews,directory,plan,registry_time,now)
    selected,sampling=sample(accepted,SPEC['quotas'])
    return selected,dict(eligibility=counts,labels=quality,sampling=sampling)


def packet_bytes(frame):
    return frame[PACKET].to_csv(index=False,lineterminator='\n').encode()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['intake','seal'])
    parser.add_argument('directory',type=Path)
    parser.add_argument('--plan-sha256',required=True)
    parser.add_argument('--registry-sha256',required=True)
    args=parser.parse_args()
    directory=args.directory
    now=datetime.now(timezone.utc)
    frame,summary=prepare(directory,args.plan_sha256,args.registry_sha256,now,args.action=='seal')
    if args.action=='intake':
        with (directory/'eligible.csv').open('x') as stream:
            frame.to_csv(stream,index=False)
    else:
        with (directory/'packet.csv').open('xb') as stream: stream.write(packet_bytes(frame))
        files={name:digest(directory/name) for name in ('plan.json','registry.json','registry_receipt.json','reviews.csv','packet.csv')}
        seal=dict(version=read_json(directory/'plan.json')['version'],state='sealed',sealed_at=now.isoformat(),
                  model_manifest_sha256=digest(HERE/'FROZEN_MODEL_MANIFEST.json'),files=files,summary=summary)
        with (directory/'seal.json').open('x') as f: json.dump(seal,f,indent=2,allow_nan=False)
    print(json.dumps(summary,indent=2,allow_nan=False))
if __name__=='__main__': main()
