"""Class-conditional descriptive statistics of retained, deduplicated URLs."""
import csv
from collections import Counter
from itertools import islice

import numpy as np
import pandas as pd

from common import COHORTS, load_data, population, sample_indices, split, write_json
from features import candidate_feature_frame
from prepare import describe_url
from training_data import DATA_DIR, deduplicate_urls


def distributions(out, smoke):
    import matplotlib.pyplot as plt
    rows, correlations, scheme_rows, comparisons, sources = [], [], [], [], {}

    def summarize(name, meta, x):
        x = x.copy().reset_index(drop=True)
        meta = meta.reset_index(drop=True)
        y = meta.y
        x['hostname_length'] = meta.hostname_length
        x['domain_frequency'] = meta.domain.map(meta.domain.value_counts()).astype(float)
        for scheme in ('http', 'https', 'schemeless'):
            x['scheme_' + scheme] = (meta.scheme == scheme).astype(int)
        for label in (0, 1):
            selected = x[y == label]
            for scheme, n in meta.scheme[y == label].value_counts().items():
                scheme_rows.append(dict(cohort=name, y=label, scheme=scheme, n=int(n),
                                        fraction=n/len(selected)))
            quantiles = selected.quantile([.1, .5, .9])
            for c in x:
                rows.append(dict(cohort=name, y=label, feature=c, n=len(selected), mean=selected[c].mean(),
                                 sd=selected[c].std(), p10=quantiles.at[.1,c],
                                 median=quantiles.at[.5,c], p90=quantiles.at[.9,c]))
        # Pearson with a binary label is the point-biserial correlation.
        with np.errstate(divide='ignore', invalid='ignore'):
            coefficients = x.astype('float64').corrwith(y)
        for feature, coefficient in coefficients.items():
            correlations.append(dict(cohort=name, feature=feature, label_r=coefficient))
        if name == 'pool':
            x.corr().to_csv(out/'results'/'feature_correlations.csv')
        for c in x:
            a, b = x.loc[y == 1, c], x.loc[y == 0, c]
            scale = np.sqrt((np.var(a.to_numpy(), dtype='float64') + np.var(b.to_numpy(), dtype='float64')) / 2) if len(a) and len(b) else np.nan
            comparisons.append(dict(cohort=name, feature=c,
                standardized_mean_difference=(a.mean()-b.mean()) / scale if scale else np.nan))

    for path in sorted(DATA_DIR.glob('*.csv')):
        print('Profiling', path.name, flush=True)
        counts = Counter()
        with path.open(encoding='utf-8-sig', newline='') as stream:
            def observed():
                for row in csv.DictReader(stream):
                    counts[row['type']] += 1
                    yield row['url'], row['type']
            samples, cleaning = deduplicate_urls(islice(observed(),0,None,100) if smoke else observed())
        if smoke:
            samples = [samples[i] for i in sample_indices(len(samples), 1500)]
        meta = pd.DataFrame(((s.url, s.domain, int(s.label == 'phishing'), *describe_url(s.url))
                             for s in samples), columns=['url','domain','y','scheme','shape','hostname_length'])
        sources[path.name] = dict(raw_classes=dict(counts), cleaning=dict(cleaning), **population(meta))
        summarize(path.stem, meta, candidate_feature_frame(meta.url))
    meta, x = load_data(out, 'pool')
    summarize('pool', meta, x)
    tr, va = split(meta.domain.to_numpy(), 42)
    for name, idx in [('train', tr), ('validation', va)]:
        summarize(name, meta.iloc[idx], x.iloc[idx])
    for name in COHORTS:
        meta, x = load_data(out, name)
        summarize(name, meta, x)
    tables = {'dataset_statistics': rows, 'label_correlations': correlations,
              'class_differences': comparisons, 'scheme_distribution': scheme_rows}
    for name, data in tables.items():
        frame = pd.DataFrame(data)
        frame.to_csv(out/'results'/f'{name}.csv', index=False)
        if name == 'dataset_statistics':
            frame.to_json(out/'results'/f'{name}.json', orient='records', indent=1)
    write_json(out/'reproducibility'/'training_sources.json', sources)
    rates = pd.DataFrame(scheme_rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    rates.query("scheme == 'http'").pivot(index='cohort',columns='y',values='fraction').fillna(0).rename(
        columns={0:'Benign',1:'Phishing'}).plot.barh(ax=axes[0],color=['#286b75','#b9633b'])
    axes[0].set(xlabel='Fraction with explicit HTTP', ylabel='')
    lengths = pd.DataFrame(rows).query("feature == 'url_length'")
    for label, color, offset in [(0,'#286b75',-.12),(1,'#b9633b',.12)]:
        data = lengths[lengths.y == label]
        pos = np.arange(len(data)) + offset
        axes[1].hlines(pos, data.p10, data.p90, color=color)
        axes[1].scatter(data['median'], pos, color=color, s=12)
    axes[1].set_yticks(np.arange(len(data)),data.cohort)
    axes[1].set_xlabel('URL characters (median and 10th–90th percentiles)')
    fig.tight_layout()
    fig.savefig(out/'results'/'distributions.png', dpi=145)
    plt.close(fig)
