"""Ancillary Phase 1 tables and its class-stratified domain bootstrap."""
import csv
import gzip
from ipaddress import ip_address

import numpy as np
import pandas as pd
from tldextract import TLDExtract

from common import ROOT, SHIPPED, load_data, read_json, write_json
from models import metrics
from training_data import url_parts


def details(out, inputs):
    reference = read_json(out/'results/baseline_metrics.json')
    meta, x = load_data(out,'phresh')
    scores = pd.read_pickle(out/'cache/historical-phresh.pkl')
    a = scores.pred_ensemble.to_numpy()
    b = scores.candidate.to_numpy() >= reference['phresh/candidate/matched']['threshold']
    meta['outcome'] = np.select([a&b,a,b],['both','shipped_only','candidate_only'],default='neither')
    meta['depth'] = pd.cut(x.path_segment_count,[-1,0,2,np.inf],labels=['root','1-2','3+'])
    meta['length'] = pd.cut(x.url_length,[-1,64,128,256,np.inf],labels=['<=64','65-128','129-256','257+'])
    meta['query'] = np.where(x.query_length>0,'present','absent')
    private = TLDExtract(cache_dir=None,suffix_list_urls=(),include_psl_private_domains=True)
    def host_group(url):
        host = url_parts(url)[1]
        try:
            ip_address(host)
            return 'IP literal'
        except ValueError:
            return 'PSL private suffix' if private(host).is_private else 'other hostname'
    months = {}
    with gzip.open(inputs/'test_url_metadata.csv.gz','rt',newline='') as stream:
        for r in csv.DictReader(stream):
            months.setdefault(r['url'].strip(),r['collection_date'][:7])
    meta['month'] = meta.url.map(months)
    meta['host_group'] = meta.url.map(host_group)
    strata, overlaps, votes = [],[],[]
    for (label,outcome),g in meta.groupby(['y','outcome']):
        overlaps.append(dict(y=label,outcome=outcome,rows=len(g),domains=g.domain.nunique()))
    for c in ('depth','length','query','scheme','host_group','month'):
        for (cell,outcome),g in meta.loc[meta.y==1].groupby([c,'outcome'],observed=True):
            strata.append(dict(dimension=c,cell=cell,outcome=outcome,n=len(g)))
    for (scheme,root,y),g in meta.groupby(['scheme',x.path_segment_count==0,'y'],observed=True):
        strata.append(dict(dimension='scheme/path/class',cell=f'{scheme}/{root}/{y}',outcome='ensemble',n=int(a[g.index].sum())))
        strata.append(dict(dimension='scheme/path/class',cell=f'{scheme}/{root}/{y}',outcome='candidate',n=int(b[g.index].sum())))
    keep = (meta.y == 1) & (meta.outcome == 'shipped_only')
    for i,name in enumerate(SHIPPED):
        votes.append(dict(model=name,voted=int(scores.loc[keep,'pred_'+name].sum()),
                          won=int((scores.loc[keep,'winner']==i).sum())))
    november,_ = load_data(out,'expanded11')
    s = pd.read_pickle(out/'cache/historical-expanded11.pkl')
    cuts = {rule:reference['expanded11/XGBoost/'+rule]['threshold'] for rule in ['october','matched']}
    counts = {}
    for (scheme,shape),g in november[november.y==0].groupby(['scheme','shape'],observed=True):
        ix=g.index
        counts[scheme+'/'+shape] = dict(n=len(ix),ensemble=int(s.pred_ensemble[ix].sum()),
                          **{k:int((s.XGBoost[ix]>=v).sum()) for k,v in cuts.items()})
    # Same classwise draw schedule and sorted domain order as the archived analysis.
    clusters = []
    for y in (0,1):
        selected = november.y == y
        tab = pd.DataFrame(dict(domain=november.domain[selected].astype(str),n=1,a=s.pred_ensemble[selected],
                          b=s.XGBoost[selected]>=cuts['october']))
        clusters.append(tab.groupby('domain',sort=True).sum().to_numpy())
    rng = np.random.default_rng(42)
    sims = []
    for _ in range(100):
        neg,pos = [d[rng.integers(len(d),size=(100,len(d)))].sum(axis=1).T for d in clusters]
        n,fa,fb=neg
        p,ta,tb=pos
        sims.append(100*np.column_stack((tb/(tb+fb)-ta/(ta+fa),(tb-ta)/p,(fb-fa)/n)))
    folder = out/'reproducibility'
    pd.DataFrame(strata).to_csv(folder/'phase1_strata.csv',index=False)
    write_json(folder/'phase1_details.json',dict(overlap=overlaps, votes=votes, november_benign=counts,
               november_ci_pp=np.quantile(np.concatenate(sims),[.025,.975],axis=0).tolist()))
