"""Prepare the reduced run from globally adjudicated, pinned source files."""
import csv
from collections import Counter

import numpy as np
import pandas as pd

from data import SOURCES, checksum, digest, feature_arrays, identity, parse, write_json
from source_context import pinned_source


def source_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


def global_conflicts(paths):
    labels = {}
    for path in paths:
        for row in source_rows(path):
            try:
                key, _, _ = identity(row['url'])
            except ValueError:
                continue
            bit = {'legitimate': 1, 'phishing': 2}[row['type']]
            labels[key] = labels.get(key, 0) | bit
    return {key for key, mask in labels.items() if mask == 3}


def prepare_smoke(out):
    paths = {source: pinned_source(source) for source in SOURCES}
    source_hashes = {path.name: digest(path) for path in paths.values()}
    conflicts = global_conflicts(paths.values())
    rows, domain_sources, profiles, excluded = {}, {}, [], set()
    for source, path in paths.items():
        bit = 1 << (source - 1)
        counts = Counter(raw=0, invalid=0, quarantined=0, sampled=0, duplicate=0)
        seen = set()
        # Preserve the historical raw row positions and source-local spellings.
        for position, row in enumerate(source_rows(path)):
            counts['raw'] += 1
            url = row['url'].strip()
            try:
                key, domain, scheme = identity(url)
            except ValueError:
                counts['invalid'] += 1
                continue
            if key in conflicts:
                counts['quarantined'] += 1
                if position % 37 == 0:
                    excluded.add(key)
                continue
            if position % 37:
                continue
            counts['sampled'] += 1
            y = int(row['type'] == 'phishing')
            counts['duplicate'] += key in seen
            seen.add(key)
            domain_sources[domain] = domain_sources.get(domain, 0) | bit
            item = rows.setdefault(key, [url, key, domain, scheme, 0, y])
            item[4] |= bit
        profiles.append(dict(source=source, **counts, unique=len(seen)))

    df = pd.DataFrame(rows.values(), columns=['url', 'key', 'domain', 'scheme', 'mask', 'y'])
    parts = (parse(url)[0] for url in df.url)
    df['home'] = [p.path in ('', '/') and not p.query for p in parts]
    for column in ('scheme', 'domain'):
        df[column] = df[column].astype('category')
    cache = out/'work'
    df.to_pickle(cache/'pool.pkl')
    pd.Series(domain_sources, name='mask').to_pickle(cache/'domain_sources.pkl')
    lex, inv = feature_arrays(df.url)
    np.save(cache/'lex.npy', lex)
    np.save(cache/'inv.npy', inv)
    pd.DataFrame(profiles).to_csv(out/'results/cleaning.csv', index=False)
    write_json(out/'results/population.json', dict(
        smoke=True, source_hashes=source_hashes,
        rows=len(df), domains=df.domain.nunique(), multi_source=int((~df['mask'].isin([1,2,4,8])).sum()),
        global_conflicts=len(conflicts), global_conflict_keys_sha256=checksum(sorted(conflicts)),
        sampled_conflicts_excluded=len(excluded), pool_sha256=digest(cache/'pool.pkl'),
        ordered_keys_sha256=checksum(df.key), membership_sha256=checksum(zip(df.key, df['mask'], df.y))))
