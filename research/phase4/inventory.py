"""Rebuild the known historical exclusion inventory offline. Publish fingerprints only."""
import csv
import gzip
import hashlib
import ipaddress
import lzma
import re
import socket
from functools import lru_cache
from pathlib import Path

import evaluate as registered
from common import COHORTS, ROOT, digest, read_json, write_json
from data import checksum, identity, parse
from training_data import normalized_url
from mining import PACKAGES_SHA
from reproducibility.snapshot import capture_records
from source_context import recover_domain

HERE = Path(__file__).resolve().parent


def token(value):
    return hashlib.sha256(value.encode('utf-8')).digest()


@lru_cache(maxsize=65536)
def canonical_host(domain):
    if ':' in domain:
        address = ipaddress.IPv6Address(domain)
        return str(address.ipv4_mapped or address)
    # inet_aton parses numeric literals locally, including shortened, integer,
    # octal and hexadecimal IPv4 forms. Never pass it a DNS name.
    if domain[:1].isdigit() and re.fullmatch(r'(?:0[xX][0-9a-fA-F]+|[0-9]+)(?:\.(?:0[xX][0-9a-fA-F]+|[0-9]+)){0,3}', domain):
        try:
            return str(ipaddress.IPv4Address(socket.inet_aton(domain)))
        except OSError:
            pass
    return domain


def isolation_identity(url):
    """Preserve frozen model input while grouping equivalent IP spellings."""
    key, domain, scheme = identity(url)
    address = canonical_host(domain)
    if address != domain:
        parts, _ = parse(url)
        return normalized_url(parts, address), address, scheme
    return key, domain, scheme


def cache_content_digest(path):
    """Generated caches may have different gzip headers for identical CSV bytes."""
    with gzip.open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def urls(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8-sig', newline='') as stream:
        yield from (row['url'] for row in csv.DictReader(stream))


def build():
    raw, keys, domains, sources = set(), set(), set(), {}
    ip_key_aliases, ip_domain_aliases = {}, {}

    def include(name, records):
        rows = invalid = unrecovered = 0
        for url in records:
            rows += 1
            raw.add(token(url))
            try:
                key, domain, _ = identity(url)
            except ValueError:
                invalid += 1
                domain = recover_domain(url)
            else:
                old_key = token(key)
                keys.add(old_key)
                if canonical_host(domain) != domain:
                    canonical_key, _, _ = isolation_identity(url)
                    ip_key_aliases[old_key] = token(canonical_key)
            if domain:
                domains.add(domain)
                address = canonical_host(domain)
                if address != domain:
                    ip_domain_aliases[domain] = address
            else:
                unrecovered += 1
        sources[name] = dict(rows=rows, invalid_keys=invalid, unrecoverable_domains=unrecovered)

    pins = read_json(HERE.parent/'configs/historical_sources.json')['files']
    for name, fingerprint in pins.items():
        base = ROOT/'backend/data' if name.startswith('dataset') else HERE.parent/'inputs'
        path = base/name
        if digest(path) != fingerprint:
            raise ValueError('Historical source changed: '+name)
        include(name, urls(path))
        sources[name]['sha256'] = fingerprint
    for name in COHORTS:
        path = HERE.parent/'cache'/(name+'.csv.gz')
        include('development/'+name, urls(path))
        sources['development/'+name]['csv_content_sha256'] = cache_content_digest(path)
    include('observed_pairs', (r[s] for r in capture_records() for s in ('http','https')))
    path = HERE.parent/'phase3/work/debian/Packages.xz'
    if digest(path) != PACKAGES_SHA:
        raise ValueError('Debian archive changed')
    with lzma.open(path, 'rt', errors='replace') as f:
        include('debian', (line[10:].strip() for line in f if line.startswith('Homepage: ')))
    sources['debian']['sha256'] = PACKAGES_SHA
    report = dict(sources=sources, raw_urls=len(raw), canonical_keys=len(keys), domains=len(domains),
                  raw_digest_set_sha256=hashlib.sha256(b''.join(sorted(raw))).hexdigest(),
                  key_digest_set_sha256=hashlib.sha256(b''.join(sorted(keys))).hexdigest(),
                  ordered_domain_sha256=checksum(sorted(domains)))
    # Retain the registered historical fingerprints, then derive the prospective
    # isolation identity from the same observations. Model inputs never change.
    keys.difference_update(ip_key_aliases)
    keys.update(ip_key_aliases.values())
    domains.difference_update(ip_domain_aliases)
    domains.update(ip_domain_aliases.values())
    report['isolation'] = dict(keys=len(keys), domains=len(domains),
        key_digest_set_sha256=hashlib.sha256(b''.join(sorted(keys))).hexdigest(),
        ordered_domain_sha256=checksum(sorted(domains)))
    return (raw, keys, domains), report


def verified_inventory():
    sets, report = build()
    if report != read_json(HERE/'datasets/exclusion_registry.json'):
        raise ValueError('Historical exclusion inventory changed')
    return sets


if __name__ == '__main__':
    sets, report = build()
    baseline = registered.excluded()
    canonical_baseline = {canonical_host(d) for d in baseline}
    if checksum(sorted(baseline)) != read_json(HERE/'exclusions.json')['ordered_domain_sha256'] or canonical_baseline - sets[2]:
        raise ValueError('Registered exclusions missing')
    write_json(HERE/'datasets/exclusion_registry.json', report)
    print('Historical domains:',len(baseline),'expanded audit:',len(sets[2]))
