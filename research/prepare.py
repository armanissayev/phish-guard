"""Reconstruct the earlier cohorts exclusively from saved URL metadata."""
import csv
import gzip
import hashlib
import json
from collections import Counter
from datetime import date
from itertools import islice

import numpy as np
import pandas as pd

from common import (ROOT, ablation_split, digest, fingerprint, indices_digest, isolation_domain,
                    isolation_groups, population, read_json, sample_indices, separated, write_json)
from evaluate import benchmark_urls
from features import candidate_feature_frame
from training_data import DATA_DIR, Sample, deduplicate_urls, registrable_domain, training_urls, url_parts

START = date(2025, 5, 24)
PINNED = 'ecc1efc3a8207f91b3953546011da5f35bc17907e7ae96ada6beb6635efa6dd7'


def describe_url(url):
    p, host = url_parts(url)
    shape = ('home' if p.path in ('', '/') and not p.query else
             'deep' if sum(bool(s) for s in p.path.split('/')) >= 2 else 'other')
    return p.scheme or 'schemeless', shape, len(host)


def cache_samples(out, name, samples):
    print('Extracting', name, len(samples), flush=True)
    meta = pd.DataFrame.from_records(((s.url, s.domain, int(s.label == 'phishing'),
                                       *describe_url(s.url)) for s in samples),
                                     columns=['url', 'domain', 'y', 'scheme', 'shape', 'hostname_length'])
    meta.to_csv(out/'cache'/f'{name}.csv.gz', index=False)
    features = candidate_feature_frame(meta.url)
    np.save(out/'cache'/f'{name}.npy', features.to_numpy(dtype=np.float32))
    membership = hashlib.sha256()
    for s in samples:
        membership.update(json.dumps(s, ensure_ascii=True).encode() + b'\n')
    return {**population(meta), 'ordered_membership_sha256': membership.hexdigest()}


def per_month(inputs, prior):
    positives = {'10': {}, '11': {}}
    known = set()
    with gzip.open(inputs/'phishtank.csv.gz', 'rt', newline='') as stream:
        for r in csv.DictReader(stream):
            if r['verified'] != 'yes' or r['online'] != 'yes':
                continue
            url = r['url'].strip()
            try:
                p, host = url_parts(url)
            except ValueError:
                continue
            domain = registrable_domain(host)
            known.add(domain)
            day = r['submission_time'][:10]
            month = day[5:7]
            if (not day.startswith('2026-') or month not in positives or
                r['verification_time'][:7] > day[:7] or p.scheme not in ('http', 'https') or domain in prior):
                continue
            record = (day, fingerprint(url), url, 'phishing')
            positives[month][domain] = min(record, positives[month].get(domain, record))
    for design in ('pilot', 'expanded'):
        earlier = set()
        for month in positives:
            records = [(d, r) for d, r in positives[month].items() if d not in earlier]
            with (inputs/design/f'benign-{month}.csv').open(newline='') as stream:
                for r in csv.DictReader(stream):
                    url = r['url'].strip()
                    domain = registrable_domain(url_parts(url)[1])
                    if domain in prior or domain in known or domain in earlier:
                        continue
                    stamp = r['capture_timestamp']
                    assert stamp.startswith('2026' + month)
                    day = f'{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}'
                    records.append((domain, (day, fingerprint(url), url, 'legitimate')))
            records.sort()
            domains = {d for d, _ in records}
            separated(domains, earlier | prior)
            earlier.update(domains)
            yield design + month, records


def reference_groups(rows):
    recorded, canonical = set(), set()
    for url, _ in rows:
        try:
            domain = registrable_domain(url_parts(url)[1])
            recorded.add(domain)
        except ValueError:
            domain = None
        group = isolation_domain(url, domain)
        if group is not None:
            canonical.add(group)
    return recorded, canonical


def prepare(out, inputs, smoke, seeds, snapshot=False):
    (out/'cache').mkdir(parents=True, exist_ok=True)
    files = sorted(DATA_DIR.glob('*.csv'))
    if [p.name for p in files] != [f'dataset{i}.csv' for i in range(1, 5)]:
        raise ValueError('Expected all four original training CSVs')
    benchmark = inputs/'test_url_metadata.csv.gz'
    if digest(benchmark) != PINNED:
        raise ValueError('PhreshPhish metadata hash differs from pinned export')
    sources = {}
    if snapshot:
        from reproducibility.snapshot import SNAPSHOT, verified
        verified()
        sources['compact_2026_snapshot'] = {'sha256': digest(SNAPSHOT), 'bytes': SNAPSHOT.stat().st_size}
    ref = read_json(ROOT/'research/configs/historical_sources.json')
    for name, expected in ref['files'].items():
        if name.startswith('dataset'):
            path = DATA_DIR/name
        elif not snapshot or name == benchmark.name:
            path = inputs/name
        else:
            continue
        actual = digest(path)
        if actual != expected:
            raise ValueError(f'Historical source hash mismatch: {name}')
        sources[name] = {'sha256': actual, 'bytes': path.stat().st_size}
    rows = training_urls(DATA_DIR)
    if smoke:
        rows = islice(rows, 0, None, 150)
    samples, cleaning = deduplicate_urls(rows)
    train_domains, canonical_training = reference_groups(training_urls(DATA_DIR))
    if smoke:
        samples = [samples[i] for i in sample_indices(len(samples), 6000)]
    stats = {'pool': {**cache_samples(out, 'pool', samples), 'full_cleaning' if not smoke else 'working_cleaning': dict(cleaning)}}
    groups = np.array([s.domain for s in samples], dtype=object)
    canonical = isolation_groups((s.url for s in samples), groups)
    splits = {}
    for seed in seeds:
        tr, va, fit_groups = ablation_split(groups, canonical, seed)
        for name, idx in [('train', tr), ('validation', va)]:
            part = [samples[i] for i in idx]
            splits[f'{seed}/{name}'] = {'rows': len(part), 'domains': len(set(fit_groups[idx])),
                'canonical_domains': len(set(canonical[idx])),
                'classes': dict(Counter(s.label for s in part)),
                'indices_sha256': indices_digest(idx)}
    del groups, canonical, fit_groups, samples, part
    raw = list(benchmark_urls(benchmark, START))
    external, cleaning = deduplicate_urls(raw, require_scheme=True)
    holdout = [s for s in external if s.domain not in train_domains]
    separated((s.domain for s in holdout), train_domains)
    separated((isolation_domain(s.url, s.domain) for s in holdout), canonical_training)
    overlap = len(external) - len(holdout)
    if smoke:
        holdout = [holdout[i] for i in sample_indices(len(holdout), 1500)]
    stats['phresh'] = {**cache_samples(out, 'phresh', holdout), 'full_cleaning': dict(cleaning),
                      'excluded_train_overlap': overlap}
    phresh_domains, canonical_phresh = reference_groups(raw)
    prior = train_domains | phresh_domains
    canonical_prior = canonical_training | canonical_phresh
    if snapshot:
        from reproducibility.snapshot import monthly_records
        monthly = monthly_records()
    else:
        monthly = per_month(inputs, prior)
    october_domains = {}
    for name, records in monthly:
        domain_groups = {d for d, _ in records}
        canonical_month = {isolation_domain(r[2], d) for d, r in records}
        separated(domain_groups, prior)
        separated(canonical_month, canonical_prior)
        if name.endswith('10'):
            october_domains[name[:-2]] = domain_groups, canonical_month
        else:
            recorded_october, canonical_october = october_domains[name[:-2]]
            separated(domain_groups, recorded_october)
            separated(canonical_month, canonical_october)
        historic_digest = fingerprint(json.dumps([r for _, r in records], ensure_ascii=True))
        if historic_digest != ref['monthly_cohort_hashes'][name]:
            raise ValueError(f'Historical cohort differs: {name}')
        samples = [Sample(r[2], r[3], d) for d, r in records]
        stats[name] = {**cache_samples(out, name, samples), 'historical_cohort_sha256': historic_digest}
    write_json(out/'reproducibility'/'manifest.json', {
        'smoke': smoke, 'monthly_source': 'compact verified snapshot' if snapshot else 'archived raw metadata', 'source_files': sources, 'cohorts': stats, 'splits': splits,
        'reference_domains': len(train_domains), 'reference_plus_phresh_domains': len(prior),
        'canonical_reference_domains': len(canonical_training),
        'split_algorithm': ('GroupShuffleSplit, 20% of groups, bundled ICANN PSL. Seed 42 retains historical '
                            'assignment and weights. Supplemental seeds group and weight by canonical web '
                            'authority. All splits and external exclusions are checked for backslash aliases.'),
        'filters': 'See research/REPRODUCIBILITY.md and prepare.py for exact selection and source revisions.',
        'models': {p.name: digest(p) for p in sorted([*(ROOT/'backend/models').glob('*.pkl'),
                        ROOT/'backend/candidates/domain_split_xgboost.ubj'])}})
