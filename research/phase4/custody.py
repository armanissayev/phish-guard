"""Offline custodian intake, blinded review, reproducible sample and sealing."""
import argparse
import json
import math
import re
import subprocess
import tempfile
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate as reg
from common import digest, read_json
from data import parse
from frozen import HERE, verify_files
from inventory import isolation_identity, token, verified_inventory
from handoff import BINARY, NAMESPACE, instant, locked, packet_bytes, principal, require, verify_signature
from statistics4 import SPEC, hash_order

ID=['source','source_record']
LABELS=[*BINARY,'presumed_benign','uncertain','conflicting','invalid']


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
    requested = set(plan['frame_ids'])
    approved = registry['approved_frames']
    require(requested and requested == set(plan['source_releases']) and requested <= approved.keys(),
            'Wrong frame versions')
    require(all(isinstance(entry.get('release'), str) and entry['release'].strip() for entry in approved.values()),
            'Source release missing from approved registry')
    for name in requested:
        release = plan['source_releases'][name]
        require(all(isinstance(release.get(k), str) and release[k].strip()
                    for k in ['source_id','release','rights','acquisition','lineage_evidence']),
                'Incomplete source provenance')
        entry = approved[name]
        require(entry.get('release') == release['release'] and entry['source_id'] == release['source_id']
                and set(entry['upstream_source_ids']) == set(release['upstream_source_ids']),
                'Source release or provenance differs from preregistration')

    # The legacy verifier validates bindings across the registry. Request every row
    # here so even unselected frames and ineligible observations constrain its lock.
    all_pins = {name: entry['sampling_frame_sha256'] for name, entry in approved.items()}
    all_rows = reg.registered_observations({'registered_frames': all_pins}, registry, directory/'frames')
    lock = instant(registry['locked_at'])
    require(instant(plan['authorized_at']) <= lock <= now and
            (all_rows.empty or all_rows.observed_at.max() <= lock), 'Invalid registry lock')
    receipt = read_json(directory/'registry_receipt.json')
    require(receipt['registry_sha256'] == registry_sha and receipt['external_deposit_ref'].strip(),
            'Missing registry deposit reference')
    frame = all_rows.loc[all_rows.sampling_frame_id.isin(requested)].copy()
    frame['observed_at'] = frame.observed_at.map(lambda t: t.isoformat())
    return plan,frame


def eligible(frame,plan,inventory):
    raw,keys,domains=inventory
    unique=frame.sort_values('sampling_frame_id').drop_duplicates(ID)
    start,end=date.fromisoformat(plan['registered_start']),date.fromisoformat(plan['registered_end'])
    counts=Counter(inventory_rows=len(frame),overlapping_source_records=len(frame)-len(unique))
    eligible_rows=[]
    for row in unique.to_dict('records'):
        try:
            k,d,s=isolation_identity(row['url'])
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


def evidence_catalog(directory):
    table = pd.read_csv(directory / 'evidence_catalog.csv', dtype=str, keep_default_na=False)
    fields = {'sha256', 'source', 'source_record', 'url', 'frame_release', 'origin_id', 'release',
              'object_type', 'observed_at', 'captured_at', 'verified_at', 'rights', 'deposit_ref'}
    require(fields <= set(table.columns), 'Incomplete evidence catalog')
    require(not table.sha256.duplicated().any(), 'Evidence object assigned more than once')
    return table.set_index('sha256').to_dict('index')


def verify_evidence(review, record, obs, release, catalog, directory, verified_objects):
    origins = []
    for kind, ref in [('archive', review.archive_sha256), ('corroboration', review.corroboration_sha256)]:
        require(re.fullmatch('[0-9a-f]{64}', ref) and ref in catalog, 'Uncatalogued evidence')
        entry = catalog[ref]
        require((entry['source'], entry['source_record']) == record and entry['url'] == obs['url']
                and instant(entry['observed_at']) == instant(obs['observed_at'])
                and entry['frame_release'] == release and entry['object_type'] == kind,
                'Evidence differs from observation or release')
        require(principal(entry['origin_id']) and all(entry[k].strip() for k in ('rights','release','deposit_ref')),
                'Missing evidence provenance')
        captured, verified = instant(entry['captured_at']), instant(entry['verified_at'])
        require(captured <= verified <= instant(review.evidence_at)
                and instant(obs['observed_at']) <= verified, 'Invalid catalog chronology')
        if kind == 'archive':
            require(instant(obs['observed_at']) <= captured, 'Archive predates the observation')
        if ref not in verified_objects:
            locked(directory / 'evidence' / ref, ref)
            verified_objects.add(ref)
        origins.append(entry['origin_id'])
    require(origins[0] != origins[1], 'Corroboration must have a separate origin')


def adjudicate(frame,reviews,directory,plan,registry_locked_at,now):
    require(not reviews.duplicated(ID+['role']).any(),'Duplicate reviewer role')
    require(set(reviews.role)<=set(['first','second','arbiter']) and set(reviews.label)<=set(LABELS),'Invalid review')
    require(set(map(tuple,reviews[ID].values))==set(map(tuple,frame[ID].values)),'Review coverage mismatch')
    assignments=plan['reviewers']
    roles = [plan['custodian'], *assignments.values()]
    require(set(assignments) == {'first','second','arbiter'} and all(principal(v) for v in roles)
            and len(set(roles)) == 4, 'Reviewer separation requires distinct canonical principals')
    catalog = evidence_catalog(directory)
    verified_objects = set()
    end = date.fromisoformat(plan['registered_end'])
    lookup=frame.set_index(ID)
    accepted=[];pairs=[];outcomes=Counter()
    for record,group in reviews.groupby(ID,sort=True):
        obs=lookup.loc[record].to_dict()
        group=group.set_index('role')
        require({'first','second'}<=set(group.index),'Two reviews required')
        for role,r in group.iterrows():
            require(r.reviewer==assignments[role] and r.blinded=='yes','Reviewer assignment or blinding absent')
            reviewed=instant(r.reviewed_at)
            require(registry_locked_at < reviewed <= now and reviewed.date() > end and instant(obs['observed_at']) <= reviewed,
                    'Invalid review chronology')
            require(r.confidence in {'low','medium','high'} and r.rationale.strip(),
                    'Missing reviewer confidence or rationale')
            if r.evidence_at or r.label in LABELS[:2]:
                require(instant(obs['observed_at'])<=instant(r.evidence_at)<=reviewed,'Invalid evidence chronology')
            if r.label in LABELS[:2]:
                release = plan['source_releases'][obs['sampling_frame_id']]['release']
                verify_evidence(r, record, obs, release, catalog, directory, verified_objects)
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
        accepted.append(dict(obs, source=record[0], source_record=record[1], final_label=final,
                             y=int(final == LABELS[0]) if final in BINARY else None,
                             first_label=a, second_label=b))
    n=len(pairs)
    agree=sum(a==b for a,b in pairs)
    left,right=Counter(a for a,_ in pairs),Counter(b for _,b in pairs)
    expected=sum(left[k]*right[k] for k in LABELS)/(n*n) if n else None
    kappa=(agree/n-expected)/(1-expected) if n and expected<1 else None
    return pd.DataFrame(accepted),dict(reviewed=n,agreement_n=agree,agreement=agree/n if n else None,kappa=kappa,
                                      disagreements=n-agree,final_categories=dict(outcomes))


def sample(frame,quotas):
    require(len(frame)>0,'No adjudicated observations')
    binary = frame.final_label.isin(BINARY)
    explicit_conflict = frame.final_label.eq('conflicting').groupby(frame.key).transform('any')
    conflict = explicit_conflict | (frame.groupby('key').y.transform('nunique') > 1)
    multi = int((frame.groupby('key').source.nunique() > 1).sum())
    eligible_binary = frame.loc[binary & ~conflict]
    clean = eligible_binary.sort_values(ID).drop_duplicates('key').copy()
    clean['y'] = clean.y.astype(int)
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
        conflicting_rows=int(conflict.sum()),duplicate_same_label_rows=len(eligible_binary)-len(clean),
        multisource_keys=multi,eligible_unique=len(clean),selected=len(chosen),phishing_scheme_quota=target)


def prepare(directory,plan_sha,registry_sha,now,review=False):
    plan,frame=configuration(directory,plan_sha,registry_sha,now)
    frame,counts=eligible(frame,plan,verified_inventory())
    if not review: return frame,counts
    registry_time = instant(json.loads(locked(directory/'registry.json', registry_sha))['locked_at'])
    reviews=pd.read_csv(directory/'reviews.csv',dtype=str,keep_default_na=False)
    accepted,quality=adjudicate(frame,reviews,directory,plan,registry_time,now)
    selected,sampling=sample(accepted,SPEC['quotas'])
    return selected,dict(eligibility=counts,labels=quality,sampling=sampling)


def seal_handoff(directory, destination, plan_sha, registry_sha, now, signing_key, signers):
    directory, destination = directory.resolve(), destination.resolve()
    require(not destination.is_relative_to(directory) and not directory.is_relative_to(destination)
            and not destination.exists(), 'Use a new handoff directory outside private custody')
    private_files = ('plan.json', 'registry.json', 'registry_receipt.json', 'reviews.csv', 'evidence_catalog.csv')
    pins = {name: digest(directory/name) for name in private_files}
    plan = json.loads(locked(directory/'plan.json', plan_sha))
    require(plan['signers_sha256'] == digest(signers), 'Signing authority differs from plan')
    selected, summary = prepare(directory, plan_sha, registry_sha, now, True)
    require(pins == {name: digest(directory/name) for name in private_files},
            'Custody inputs changed during sealing')
    # Publish together. A failed check or signature never leaves a partial handoff.
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staging = Path(tmp) / 'handoff'
        staging.mkdir(mode=0o700)
        packet = staging / 'packet.csv'
        packet.write_bytes(packet_bytes(selected))
        seal = dict(format=NAMESPACE, version=plan['version'], custodian=plan['custodian'],
                    signers_sha256=plan['signers_sha256'], sealed_at=now.isoformat(),
                    model_manifest_sha256=plan['model_manifest_sha256'], plan_sha256=plan_sha,
                    registry_sha256=registry_sha, private_files_sha256=pins,
                    packet_sha256=digest(packet), summary=summary)
        data = (json.dumps(seal, indent=2, allow_nan=False) + '\n').encode()
        (staging / 'seal.json').write_bytes(data)
        signature = subprocess.run(['ssh-keygen', '-Y', 'sign', '-f', str(signing_key), '-n', NAMESPACE],
                                   input=data, stdout=subprocess.PIPE, check=True)
        (staging / 'seal.sig').write_bytes(signature.stdout)
        verify_signature(data, staging/'seal.sig', signers, plan['custodian'])
        staging.rename(destination)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for action in ('intake', 'seal'):
        command = actions.add_parser(action)
        command.add_argument('directory', type=Path)
        command.add_argument('--plan-sha256', required=True)
        command.add_argument('--registry-sha256', required=True)
        if action == 'seal':
            command.add_argument('--handoff', type=Path, required=True)
            command.add_argument('--signing-key', type=Path, required=True)
            command.add_argument('--allowed-signers', type=Path, required=True)
    args = parser.parse_args()
    now = datetime.now(timezone.utc)
    if args.action == 'intake':
        frame, summary = prepare(args.directory, args.plan_sha256, args.registry_sha256, now)
        with (args.directory/'eligible.csv').open('x') as stream:
            frame.to_csv(stream, index=False)
    else:
        summary = seal_handoff(args.directory, args.handoff, args.plan_sha256, args.registry_sha256,
                               now, args.signing_key, args.allowed_signers)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
