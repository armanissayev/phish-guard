"""Portable subset of historical metadata for replay without the changing live feeds."""
import gzip
import io
import json
from pathlib import Path

from common import ROOT, digest, read_json, write_json

HERE = Path(__file__).resolve().parent
SNAPSHOT = HERE/'cohort_snapshot.json.gz'


def verified():
    if digest(SNAPSHOT) != read_json(HERE/'snapshot_manifest.json')['sha256']:
        raise ValueError('Corrupt 2026 snapshot')


def payload():
    verified()
    with gzip.open(SNAPSHOT,'rt') as f:
        return json.load(f)


def monthly_records():
    yield from payload()['monthly'].items()


def capture_records():
    yield from payload()['observed_pairs']


def pack(inputs, out):
    from common import load_data
    from evaluate import benchmark_urls
    from prepare import START, per_month
    from protocol import captured
    from training_data import DATA_DIR, registrable_domain, training_domains, url_parts
    prior = training_domains(DATA_DIR)
    for url,_ in benchmark_urls(inputs/'test_url_metadata.csv.gz',START):
        try:
            prior.add(registrable_domain(url_parts(url)[1]))
        except ValueError:
            continue
    eligible = {}
    for month in ('10','11'):
        meta,_=load_data(out,'expanded'+month)
        eligible[month]=set(meta.loc[meta.y==0,'domain'])
    data = dict(monthly=dict(per_month(inputs,prior)),observed_pairs=list(captured(inputs,eligible)))
    with SNAPSHOT.open('wb') as raw, gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as compressed:
        compressed.write(json.dumps(data,separators=(',',':')).encode())
    write_json(HERE/'snapshot_manifest.json',dict(sha256=digest(SNAPSHOT),
        monthly_rows={k:len(v) for k,v in data['monthly'].items()},observed_pairs=len(data['observed_pairs']),
        source_manifest='manifest.json', encoding='gzip-compressed JSON of inert strings and capture metadata'))


if __name__ == '__main__':
    pack(ROOT/'research/inputs',ROOT/'research')
