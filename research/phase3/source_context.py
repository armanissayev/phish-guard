"""Raw source provenance for transfer experiments, independent of the frozen feature code."""
import csv
import ipaddress
import re
from functools import lru_cache
from urllib.parse import unquote

import numpy as np

from data import (HERE, ROOT, SCHEME, check_split, checksum, digest, feature_arrays,
                  identity, partition, read_json, registrable_domain, take, url_parts)


def recover_domain(url):
    """Recover an authority for exclusion even when its URL cannot be scored."""
    spelling = url.strip().replace('\\', '/')
    match = SCHEME.match(spelling)
    if match:
        spelling = match[1] + '://' + spelling[match.end():].lstrip('/')
    if spelling.startswith('//'):
        spelling = '//' + spelling.lstrip('/')
    try:
        _, host = url_parts(spelling)
        host = unquote(host, errors='strict').rstrip('.').encode('idna').decode().lower()
        if ':' in host:
            return str(ipaddress.IPv6Address(host))
        if all(re.fullmatch(r'[a-z0-9_-]+', label) for label in host.split('.')):
            return registrable_domain(host)
    except (ValueError, UnicodeError):
        pass
    return None


def scan_source(path, wanted):
    domains = set()
    spellings = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            url = row['url'].strip()
            try:
                key, domain, _ = identity(url)
            except ValueError:
                domain = recover_domain(url)
            else:
                if key in wanted:
                    spellings.setdefault(key, url)
            if domain:
                domains.add(domain)
    if wanted.difference(spellings):
        raise ValueError(f'Missing source-local spellings in {path.name}')
    return domains, spellings


def pinned_source(source):
    path = ROOT / 'backend/data' / f'dataset{source}.csv'
    if digest(path) != read_json(HERE.parent/'configs/historical_sources.json')['files'][path.name]:
        raise ValueError(f'Unpinned source: {path.name}')
    return path


@lru_cache(maxsize=1)
def raw_source_domains():
    from data import SOURCES
    domains = set()
    for source in SOURCES:
        blocked, _ = scan_source(pinned_source(source), set())
        domains.update(blocked)
    return frozenset(domains)


def local_case(data, arrays, ids, spellings):
    part = data.iloc[ids].copy()
    local = part.key.map(spellings)
    if local.isna().any():
        raise ValueError('Scored key missing from held source')
    changed = (local != part.url).to_numpy()
    features = tuple(a[ids] for a in arrays)
    if changed.any():
        replacements = feature_arrays(local[changed])
        for dest, values in zip(features, replacements, strict=True):
            dest[changed] = values
    part['url'] = local
    return part, features, int(changed.sum())


def source_fold(data, arrays, source, smoke):
    bit = 1 << (source - 1)
    member = (data['mask'].to_numpy() & bit) != 0
    held = take(np.flatnonzero(member), 3000 if smoke else 50000, 42)
    # Capping the reference fit leaves its other four partitions identical.
    ordinary = partition(data, 42, smoke=smoke)
    reference = ordinary['select'][member[ordinary['select']]]
    wanted = set(data.key.iloc[np.r_[held, reference]])
    blocked, spellings = scan_source(pinned_source(source), wanted)
    eligible = ~data.domain.isin(blocked).to_numpy()
    parts = partition(data, 42, eligible, smoke)
    ordinary = partition(data, 42, smoke=smoke, fit_cap=len(parts['fit']))
    parts['fit'] = take(parts['fit'], len(ordinary['fit']), 42)
    check_split(data, dict(parts, held_source=held))
    audit = {}
    for role, ids in parts.items():
        overlap = len(set(data.domain.iloc[ids]) & blocked)
        if overlap or member[ids].any():
            raise ValueError(f'Source {source} leakage in {role}')
        audit[role + '_raw_domain_overlap'] = overlap
    local, features, changed = local_case(data, arrays, held, spellings)
    ref, ref_features, ref_changed = local_case(data, arrays, reference, spellings)
    audit.update(source=source, holdout_rows=int(member.sum()),
                 removed_other_rows=int((~eligible & ~member).sum()),
                 removed_other_domains=data.domain[~eligible & ~member].nunique(),
                 shared_key_rows=int((member & (data['mask'] != bit)).sum()),
                 raw_held_domains=len(blocked), raw_domains_sha256=checksum(sorted(blocked)),
                 retained_fit=len(parts['fit']), test_n=len(held), fit_test_domain_overlap=0,
                 held_spelling_changes=changed, reference_spelling_changes=ref_changed,
                 held_spellings_sha256=checksum(local.url), reference_spellings_sha256=checksum(ref.url))
    return parts, ordinary, (local, features), (ref, ref_features), audit
