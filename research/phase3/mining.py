"""Dated catalog mining with source/domain exclusions and immutable URL fingerprints."""
import hashlib
import lzma
import re
from pathlib import Path
import numpy as np
import pandas as pd
from data import HERE,checksum,digest,feature_arrays,identity,parse,read_json,write_json
from reproducibility.snapshot import monthly_records

ARCHIVE='https://snapshot.debian.org/archive/debian/20230612T000000Z/dists/bookworm/'
PACKAGES_SHA='5a9cad7ffca4de38fe2a57d51586c2a05c6e57fb688227f1b8e0bd15369c45de'
def catalog(out,smoke):
    cache=HERE/'work/debian'; package=cache/'Packages.xz';release=cache/'Release'
    manifest=out/'data_interventions/mining.json'
    if not package.exists() or not release.exists():
        write_json(manifest,{'available':False,'reason':'Debian release metadata missing','archive':ARCHIVE})
        return None
    if digest(package)!=PACKAGES_SHA or not re.search(r'^ '+PACKAGES_SHA+r'\s+\d+ main/binary-amd64/Packages.xz$',release.read_text(),re.M):
        raise ValueError('Debian snapshot integrity failure')
    domain_ref=pd.read_pickle(out/'work/domain_sources.pkl')
    excluded=set(domain_ref.index)
    if smoke:
        # The small run still excludes the full raw source domain inventory.
        from prepare import reference_groups
        from training_data import training_urls
        full_path=HERE/'work/domain_sources.pkl'
        if full_path.exists(): excluded.update(pd.read_pickle(full_path).index)
        else: excluded.update(reference_groups(training_urls())[1])
    import gzip,csv
    from common import COHORTS
    for cohort in COHORTS:
        with gzip.open(HERE.parent/'cache'/f'{cohort}.csv.gz','rt',newline='') as f:
            for row in csv.DictReader(f):
                try: excluded.add(identity(row['url'])[1])
                except ValueError:continue
    feed=HERE.parent/'inputs/phishtank.csv.gz'
    if digest(feed)!=read_json(HERE.parent/'configs/historical_sources.json')['files']['phishtank.csv.gz']:
        raise ValueError('Feed fingerprint mismatch')
    with gzip.open(feed,'rt',newline='') as f:
        for row in csv.DictReader(f):
            try: excluded.add(identity(row['url'])[1])
            except ValueError:continue
    found={}
    for line in lzma.open(package,'rt',errors='replace'):
        if not line.startswith('Homepage: '):continue
        u=line[10:].strip()
        if not u.lower().startswith(('http://','https://')):continue
        try: key,domain,scheme=identity(u);p,h=parse(u)
        except ValueError:continue
        if domain in excluded or key in found:continue
        flags=[name for name,yes in [('http_home',scheme=='http' and p.path in ('','/')),
            ('http_deep',scheme=='http' and p.path.strip('/')),('auth',re.search('login|signin|auth',u,re.I)),
            ('long',len(u)>64),('query',len(p.query)>15),('keyword',re.search('secure|password|bank|verify',u,re.I)),
            ('brand',re.search('apple|google|amazon|microsoft|paypal',u,re.I))] if yes]
        if flags: found[key]=(u,key,domain,scheme,0,0,p.path in ('','/'),','.join(flags))
    selected=sorted(found.values(),key=lambda r:hashlib.sha256(r[1].encode()).digest())[:(180 if smoke else 3000)]
    df=pd.DataFrame(selected,columns=['url','key','domain','scheme','mask','y','home','strata'])
    if df.empty:return None
    df['label_quality']='presumed-benign'; export=df.drop(columns=['url','key','domain']).assign(
        key_sha256=df.key.map(lambda k:hashlib.sha256(k.encode()).hexdigest()),domain_sha256=df.domain.map(lambda k:hashlib.sha256(k.encode()).hexdigest()))
    export.to_csv(out/'data_interventions/mined_membership.csv',index=False)
    write_json(manifest,dict(available=True,archive=ARCHIVE,package_sha256=PACKAGES_SHA,release_sha256=digest(release),
        release_date=next(l for l in release.read_text().splitlines() if l.startswith('Date:')),
        n=len(df),domains=df.domain.nunique(),eligible=len(found),ordered_keys_sha256=checksum(df.key),
        overlaps=len(set(df.domain)&excluded),verified_benign=0,quality='Presumed benign from archived Debian maintainer Homepage field. No target contacted.'))
    return df,feature_arrays(df.url)
