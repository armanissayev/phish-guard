import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from data import identity,invariant,partition,check_split

class FoundationTests(unittest.TestCase):
    def test_aliases_and_malformed(self):
        self.assertEqual(identity(r'HTTP://192.0.2.1\dir')[1],'192.0.2.1')
        self.assertEqual(identity('https://FOO.example.org:443/#one')[0],identity('https://foo.example.org/')[0])
        self.assertEqual(identity('a.example.org/path')[2],'schemeless')
        with self.assertRaises(ValueError): identity('ftp://example.org/x')
        with self.assertRaises(ValueError): identity('http://example.org:no/x')

    def test_scheme_replacement_property(self):
        rng=np.random.default_rng(42)
        for _ in range(1200):
            text=''.join(rng.choice(list('abc045-%._'),size=rng.integers(1,40)))
            tail=rng.choice(['example.org','a.example.org','[::1]','192.0.2.1'])+rng.choice(['',':443',':80',':8000'])+'/'+text+'?a='+text+'#title'
            self.assertEqual(invariant('http://'+tail),invariant('https://'+tail))
            self.assertEqual(invariant(tail),invariant('https://'+tail))

    def test_domain_partition(self):
        df=pd.DataFrame({'domain':[str(i//3) for i in range(600)],'key':list(map(str,range(600)))})
        for seed in (42,123,2026):
            a=partition(df,seed)
            b=partition(df,seed)
            self.assertTrue(all(np.array_equal(a[k],b[k]) for k in a))
            with self.assertRaises(ValueError):check_split(df,dict(a,leak=a['fit']))

class ExperimentTests(unittest.TestCase):
    def test_multiple_sources_and_conflicts(self):
        import tempfile,json
        from unittest.mock import patch
        import data
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);dest=root/'backend/data';dest.mkdir(parents=True)
            out=root/'run';(out/'results').mkdir(parents=True)
            for i in data.SOURCES:
                text='url,type\nhttps://s'+str(i)+'.test/a,legitimate\n'
                if i in (1,2):text+='https://example.org:443/,legitimate\nhttps://bad.test/a,'+('phishing' if i==1 else 'legitimate')+'\n'
                (dest/f'dataset{i}.csv').write_text(text)
            ref={'files':{p.name:data.digest(p) for p in dest.glob('*.csv')}}
            with patch.object(data,'ROOT',root),patch.object(data,'read_json',return_value=ref):data.prepare(out)
            d,_=data.pool(out)
            self.assertEqual(d.loc[d.domain=='example.org','mask'].item(),3)
            self.assertNotIn('bad.test',set(d.domain))
            self.assertEqual(pd.read_pickle(out/'work/domain_sources.pkl')['bad.test'],3)
            self.assertEqual(json.loads((out/'results/population.json').read_text())['global_conflicts'],1)

    def test_calibration_isolation_and_monotonicity(self):
        from operating import apply,mappings
        d=pd.DataFrame({'domain':list(map(str,range(800))),'key':list(map(str,range(800)))})
        p=partition(d,42)
        self.assertFalse(set(p['cal']) & set(np.r_[p['fit'],p['stop'],p['threshold'],p['select']]))
        s=np.linspace(.01,.99,120);y=(s+.12*np.sin(np.arange(120))>.5).astype(int)
        for name,params in mappings(y,s).items():self.assertTrue((np.diff(apply(s,name,params))>=0).all())

    def test_weights_and_overlap_purge(self):
        from experiments import weights
        d=pd.DataFrame(dict(domain=['a','a','b','c'],y=[0,0,1,1],scheme=['http']*4,home=[True]*4,mask=[1,1,2,3]))
        for w in ['domain','source','source_domain','cell']:
            v=weights(d,w);self.assertAlmostEqual(v.mean(),1);self.assertTrue((v>0).all())
        self.assertAlmostEqual(weights(d,'domain')[2]/weights(d,'domain')[0],np.sqrt(2))
        domains=set(d.loc[(d['mask']&2)!=0,'domain'])
        self.assertFalse(set(d.loc[~d.domain.isin(domains),'domain'])&domains)

    def test_threshold_constraints_ties_and_infeasibility(self):
        from operating import thresholds,counts
        d=pd.DataFrame(dict(y=[0,0,0,0,1,1]*20,mask=[1,2,3,1,1,2]*20,
            domain=[str(i) for i in range(120)],scheme=['http','https']*60))
        s=np.tile([.1,.3,.5,.5,.9,.95],20)
        for r in thresholds(d,s,support=1):
            if r['policy'] in ('T1','T3','T4','T5'):
                self.assertLessEqual(counts(d,s,r['t'])['fpr'],r['budget'])
            if r['policy']=='T4':self.assertLessEqual(counts(d[d.scheme=='http'],s[d.scheme=='http'],r['t'])['fpr'],.1)
        self.assertTrue(all(not r['useful'] for r in thresholds(d,np.zeros(len(d)),support=1)))
        self.assertTrue(np.isnan(counts(d[d.y==1],s[d.y==1],.5)['fpr']))
        from operating import ranking
        self.assertEqual(ranking([1,1],np.array([.8,.3])),dict(ap=1.,roc_auc=None))
        self.assertEqual(ranking([0,0],np.array([.8,.3])),dict(ap=None,roc_auc=None))

    def test_bootstrap_paired_mixed_label_clusters(self):
        from evaluation import bootstrap
        y=np.array([0,1,1,0]*12);d=np.repeat(np.arange(24),2);a=y==1
        result=bootstrap(d,y,a,a,400,42)
        self.assertEqual(result['recall_low'],0);self.assertEqual(result['fpr_high'],0)
        self.assertEqual(result,bootstrap(d,y,a,a,400,42))

    def test_temporal_and_holdout_guard(self):
        from external import dev_frame
        from importlib.util import spec_from_file_location,module_from_spec
        from datetime import date
        with self.assertRaises(ValueError):dev_frame('independent_phase4',set(),False)
        spec=spec_from_file_location('future_eval',Path(__file__).resolve().parents[2]/'phase4/evaluate.py')
        mod=module_from_spec(spec);spec.loader.exec_module(mod)
        df=pd.DataFrame([dict(url='https://example.org/a',y=0,observed_at='2025-01-02T12:00:00Z',source='fixture',
            label_quality='adjudicated',source_record='fixture-1',sampling_weight=1)])
        with self.assertRaises(ValueError):mod.verify_packet(df,date(2027,1,1),set())
        df['observed_at']='2027-01-02T12:00:00Z'
        with self.assertRaises(ValueError):mod.verify_packet(df,date(2027,1,1),{'example.org'})
        self.assertEqual(mod.verify_packet(df,date(2027,1,1),set()).domain.item(),'example.org')

    def test_native_api_and_frozen_candidate(self):
        from common import ROOT,read_json,digest
        from fastapi.testclient import TestClient
        from predict import predict_urls
        from server import app
        urls=['https://example.org/','http://example.net/path']
        with TestClient(app) as c:
            for u,p in zip(urls,predict_urls(urls)):
                self.assertEqual(c.post('/predict',json={'url':u}).json(),p)
        ref=read_json(ROOT/'research/configs/historical_sources.json')['models']
        for file,sha in ref.items():
            folder='candidates' if file.endswith('.ubj') else 'models'
            self.assertEqual(digest(ROOT/'backend'/folder/file),sha)
        folder=ROOT/'research/phase4'
        self.assertEqual(digest(folder/'candidate.ubj'),read_json(folder/'candidate.json')['sha256'])
