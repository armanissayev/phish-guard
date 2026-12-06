"""Offline canonical identity, feature matrices, and provenance for Phase 3."""
import csv
import hashlib
import ipaddress
import json
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlunsplit

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import EXTENDED, LEGACY, ROOT, digest, read_json, write_json
from features import candidate_feature_frame
from training_data import normalized_url, registrable_domain, url_parts

SOURCES = (1, 2, 3, 4)
SCHEME = re.compile(r'^(https?):', re.I)
INV = ['host_length','path_length','query_length','host_entropy','path_entropy','query_entropy',
       'host_digits','host_hyphens','host_labels','longest_label','path_segments','longest_segment',
       'digit_letter_ratio','query_parameters','percent_escapes','keyword','brand','ip_literal',
       'explicit_port','port_number','userinfo','special_fraction','digit_fraction']
REPS = {'A':'original','B':'extended','C':'extended','D':'no_flag','E':'invariant','F':'invariant'}
COLS = {'original':LEGACY,'extended':EXTENDED,'no_flag':[x for x in EXTENDED if x!='is_https'],'invariant':INV}
ROLES = ['fit','stop','cal','threshold','select']

def checksum(items):
    h=hashlib.sha256()
    for item in items:
        h.update(str(item).encode()); h.update(b'\n')
    return h.hexdigest()

def parse(url):
    spelling=url.strip().replace('\\','/')
    m=SCHEME.match(spelling)
    if m:
        spelling=m[1].lower()+'://'+spelling[m.end():].lstrip('/')
    if spelling.startswith('//'):
        spelling='//'+spelling.lstrip('/')
    p,host=url_parts(spelling)
    if p.scheme not in ('','http','https') or any(c in host for c in '%<>|'):
        raise ValueError('Unsupported web authority')
    _=p.port
    return p,host

def identity(url):
    p,h=parse(url)
    return normalized_url(p,h),registrable_domain(h),p.scheme or 'schemeless'

def entropy(s):
    n=len(s)
    if not n: return 0.
    from math import log2
    return -sum((k/n)*log2(k/n) for k in Counter(s).values())

@lru_cache(maxsize=65536)
def ip_literal(host):
    try: ipaddress.ip_address(host); return 1
    except ValueError: return 0

def invariant(url):
    p,h=parse(url)
    labels=h.split('.'); seg=[s for s in p.path.split('/') if s]
    body=h+p.path+('?'+p.query if p.query else '')
    digits=sum(c.isdigit() for c in body); letters=sum(c.isalpha() for c in body)
    return (len(h),len(p.path),len(p.query),entropy(h),entropy(p.path),entropy(p.query),
        sum(c.isdigit() for c in h),h.count('-'),len(labels),max(map(len,labels)),len(seg),max(map(len,seg),default=0),
        digits/max(1,letters),1+p.query.count('&') if p.query else 0,len(re.findall(r'%[0-9a-fA-F]{2}',body)),
        int(any(k in body.lower() for k in ('login','secure','account','banking','confirm','verify','paypal','password'))),
        int(any(k in h for k in ('google','facebook','amazon','apple','microsoft','paypal','yahoo','instagram'))),
        ip_literal(h),int(p.port is not None),p.port or 0,int('@' in p.netloc),
        sum(not c.isalnum() for c in body)/max(len(body),1),digits/max(len(body),1))

def feature_arrays(urls):
    # Historical columns use original spelling where the Phase 2 extractor parses it.
    def legacy_batch(batch):
        try: return candidate_feature_frame(batch).to_numpy()
        except ValueError:
            rows=[]
            for u in batch:
                try: rows.append(candidate_feature_frame([u]).to_numpy()[0])
                except ValueError:
                    p,h=parse(u)
                    rows.append(candidate_feature_frame([normalized_url(p,h)]).to_numpy()[0])
            return np.array(rows)
    urls=list(urls)
    return (np.concatenate([legacy_batch(urls[i:i+8192]) for i in range(0,len(urls),8192)]),
            np.asarray([invariant(u) for u in urls],dtype=np.float32))

def matrix(arrays,rep):
    lex,inv=arrays
    if rep=='invariant': return inv
    if rep=='original': return lex[:,:len(LEGACY)]
    if rep=='no_flag': return lex[:,1:]
    return lex

def prepare(out,smoke=False):
    cache=out/'work'; cache.mkdir(parents=True,exist_ok=True)
    ref=read_json(HERE.parent/'configs/historical_sources.json')['files']
    source_hash={}; rows={}; domain_sources={}; profiles=[]; bit_for=lambda s:1<<(s-1)
    for s in SOURCES:
        path=ROOT/'backend/data'/f'dataset{s}.csv'
        source_hash[path.name]=digest(path)
        if source_hash[path.name]!=ref[path.name]: raise ValueError('Unpinned source file')
        counts=Counter(); seen=set(); local_labels={}
        with path.open(encoding='utf-8-sig',newline='') as f:
            for i,r in enumerate(csv.DictReader(f)):
                if smoke and i%37: continue
                counts['raw']+=1
                try: key,domain,scheme=identity(r['url'])
                except ValueError: counts['invalid']+=1;continue
                y={'phishing':1,'legitimate':0}[r['type']]
                counts['raw_positive']+=y
                counts['duplicate']+=int(key in seen);seen.add(key)
                local_labels[key]=local_labels.get(key,0)|(1<<y)
                domain_sources[domain]=domain_sources.get(domain,0)|bit_for(s)
                if key not in rows: rows[key]=[r['url'].strip(),domain,scheme,0,0]
                item=rows[key];item[3]|=bit_for(s);item[4]|=1<<y
        counts['unique']=len(seen);counts['within_source_conflicting_keys']=sum(v==3 for v in local_labels.values())
        profiles.append(dict(source=s,**counts))
    conflict=sum(v[4]==3 for v in rows.values())
    df=pd.DataFrame.from_records(((u,k,d,sc,m,int(labels==2)) for k,(u,d,sc,m,labels) in rows.items() if labels!=3),
                                 columns=['url','key','domain','scheme','mask','y'])
    del rows
    df['home']=[parse(u)[0].path in ('','/') and not parse(u)[0].query for u in df.url]
    for c in ['scheme','domain']: df[c]=df[c].astype('category')
    df.to_pickle(cache/'pool.pkl')
    pd.Series(domain_sources,name='mask').to_pickle(cache/'domain_sources.pkl')
    lex,inv=feature_arrays(df.url);np.save(cache/'lex.npy',lex);np.save(cache/'inv.npy',inv)
    pd.DataFrame(profiles).to_csv(out/'results/cleaning.csv',index=False)
    write_json(out/'results/population.json',dict(source_hashes=source_hash,rows=len(df),domains=df.domain.nunique(),
        multi_source=int((~df['mask'].isin([1,2,4,8])).sum()),global_conflicts=conflict,
        ordered_keys_sha256=checksum(df.key),membership_sha256=checksum(zip(df.key,df['mask'],df.y)),smoke=smoke))

def pool(out):
    w=out/'work'
    return pd.read_pickle(w/'pool.pkl'),(np.load(w/'lex.npy',mmap_mode='r'),np.load(w/'inv.npy',mmap_mode='r'))

def take(ids,n,seed):
    ids=np.asarray(ids)
    return np.sort(np.random.default_rng(seed).choice(ids,n,replace=False)) if len(ids)>n else ids

def partition(df,seed,eligible=None,smoke=False,fit_cap=None):
    keep=np.ones(len(df),bool) if eligible is None else eligible
    codes,domains=pd.factorize(df.domain[keep],sort=True)
    assignment=np.random.default_rng(seed).permutation(len(domains))
    role=np.full(len(df),-1,dtype=np.int8)
    role[keep]=np.searchsorted([.6,.7,.8,.9],(assignment+.5)/len(domains))[codes]
    parts={}
    for i,name in enumerate(ROLES):
        cap=(3500 if smoke else 100000) if i==0 else (1600 if smoke else 30000)
        if i==0 and fit_cap is not None: cap=min(cap,fit_cap)
        parts[name]=take(np.flatnonzero(keep & (role==i)),cap,seed+i)
    check_split(df,parts)
    return parts

def check_split(df,parts):
    domains=set(); keys=set()
    for ids in parts.values():
        part=df.iloc[ids]; d=set(part.domain); k=set(part.key)
        if not domains.isdisjoint(d) or not keys.isdisjoint(k) or len(k)!=len(part):
            raise ValueError('Domain or normalized URL leakage')
        domains.update(d);keys.update(k)
