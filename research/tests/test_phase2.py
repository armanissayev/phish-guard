import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import LEGACY, ablation_split, isolation_domain, isolation_groups, separated, split
from evaluation import bootstrap
from features import candidate_feature_frame, feature_frame
from models import cap, freeze, legacy_predictions, metrics, original_models
from protocol import versions
from training_data import deduplicate_urls, normalized_url, registrable_domain, url_parts


class ResearchTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(normalized_url(*url_parts('HTTPS://ExAmPle.org:443#frag')), 'https://example.org/')
        self.assertEqual(normalized_url(*url_parts('http://example.org:8080/a?q=1#x')), 'http://example.org:8080/a?q=1')

    def test_duplicates_and_conflicts(self):
        a='https://example.org'
        samples, clean = deduplicate_urls([(a,'legitimate'),(a+'/#b','legitimate'),(a,'phishing'),
                                          (a,'legitimate'),('ftp://example.org','legitimate')])
        self.assertEqual(samples,[])
        self.assertEqual((clean['duplicates'],clean['conflicting_keys'],clean['invalid']),(2,1,1))

    def test_domain(self):
        self.assertEqual(registrable_domain(url_parts('a.store.example.co.uk')[1]),'example.co.uk')
        self.assertEqual(registrable_domain('127.0.0.1'),'127.0.0.1')

    def test_backslash_authority_aliases(self):
        ip = '192.0.2.1'
        for url in [ip + r'\path', 'http://' + ip + r'\path', r'https:\\192.0.2.1\path',
                    r'HTTP:/\192.0.2.1\elsewhere.test', r'https://192.0.2.1/path?q=elsewhere.test\file']:
            with self.subTest(url=url):
                self.assertEqual(isolation_domain(url, url), ip)
        self.assertEqual(isolation_domain(r'https://a.example.org\path', 'a.example.org\\path'), 'example.org')
        self.assertEqual(isolation_domain('https://a.example.org/path', 'example.org'), 'example.org')
        self.assertEqual(isolation_domain(r'ftp://a.example.org\file', 'example.org'), 'example.org')

    def test_corrected_split_and_weight_groups(self):
        for seed, others in [(123,8), (2026,12), (42,16)]:
            urls = ['192.0.2.1', r'192.0.2.1\path', *[f'host{i}.test' for i in range(others)]]
            recorded = np.array([registrable_domain(url_parts(u)[1]) for u in urls], dtype=object)
            canonical = isolation_groups(urls, recorded)
            old_train, old_validation = split(recorded, seed)
            train, validation, weight_groups = ablation_split(recorded, canonical, seed)
            self.assertTrue(set(canonical[train]).isdisjoint(canonical[validation]))
            if seed == 42:
                np.testing.assert_array_equal(train, old_train)
                np.testing.assert_array_equal(validation, old_validation)
                np.testing.assert_array_equal(weight_groups, recorded)
            else:
                self.assertEqual(set(canonical[old_train]) & set(canonical[old_validation]), {'192.0.2.1'})
                self.assertEqual(weight_groups[0], weight_groups[1])

    def test_isolation_and_seed(self):
        groups=np.array([str(i//4) for i in range(250)])
        for seed in [42,123,2026]:
            a,b=split(groups,seed)
            self.assertFalse(set(groups[a]) & set(groups[b]))
            np.testing.assert_array_equal(a,split(groups,seed)[0])
        with self.assertRaises(ValueError):
            separated(['a','b'],['b','c'])

    def test_features(self):
        urls=['http://example.test','https://example.test/a?q=3','example.test/a']
        np.testing.assert_allclose(candidate_feature_frame(urls)[LEGACY],feature_frame(urls),rtol=1e-6)
        self.assertEqual(candidate_feature_frame(urls).shape,(3,25))

    def test_label_mapping_and_api(self):
        from fastapi.testclient import TestClient
        from server import app
        from predict import predict_urls
        urls=['http://example.test/','https://example.test/blog/a','example.test/a']
        models,_=original_models()
        scores,votes,winners=legacy_predictions(models,feature_frame(urls))
        native=predict_urls(urls)
        with TestClient(app) as client:
            self.assertEqual(client.get('/health').json()['status'],'healthy')
            for i,(url,r) in enumerate(zip(urls,native)):
                self.assertEqual(client.post('/predict',json={'url':url}).json(),r)
                self.assertEqual(r['prediction']=='phishing',votes['ensemble'][i])
                self.assertEqual(r['best_model'],['XGBoost','SVM','Logistic Regression'][winners[i]])
                conf=scores['ensemble'][i] if votes['ensemble'][i] else 1-scores['ensemble'][i]
                self.assertAlmostEqual(r['confidence'],conf,places=3)
            self.assertEqual(client.post('/predict',json={}).status_code,422)
        np.testing.assert_allclose(scores['XGBoost'],models['XGBoost'].predict_proba(feature_frame(urls))[:,0])

    def test_threshold_and_tied_budget(self):
        y=np.array([0,0,0,0,1,1])
        s=np.array([.1,.4,.4,.9,.8,.95],dtype='float32')
        chosen=freeze(y,s,.25)
        self.assertEqual(metrics(y,s>=chosen)['recall'],1)
        self.assertLessEqual(metrics(y,s>=chosen)['fpr'],.25)
        self.assertEqual(metrics(y,s>=cap(y,s,2))['fp'],1)
        high=np.array([.9,.9,.9,.9,.2,.2])
        self.assertFalse((high>=freeze(y,high,0)).any())
        with self.assertRaises(ValueError):
            freeze(np.zeros(6),s,.05)

    def test_metrics(self):
        y=np.array([1,1,0,0,0])
        s=np.array([.9,.6,.8,.4,.1])
        m=metrics(y,s>=.7,s)
        self.assertEqual([m[k] for k in ['tp','fp','tn','fn']],[1,1,2,1])
        for k,v in dict(recall=.5,precision=.5,f1=.5,fnr=.5,fpr=1/3,ap=5/6,roc_auc=5/6).items():
            self.assertAlmostEqual(m[k],v)
        self.assertIsNone(metrics([1],[False])['precision'])

    def test_protocol(self):
        self.assertEqual(versions('https://X.test:80/a?b=1#z'),('http://X.test:80/a?b=1#z','https://X.test:80/a?b=1#z'))
        self.assertIsNone(versions('example.test/foo'))
        self.assertIsNone(versions('ftp://example.test/foo'))

    def test_bootstrap_keeps_clusters_paired(self):
        y=np.array([1,0,1,0,1,0])
        a=np.array([1,1,0,0,1,0],bool)
        b=np.array([0,0,1,1,0,1],bool)
        domains=['x','x','y','y','z','z']
        same=bootstrap(domains,y,a,a,100)
        self.assertEqual(same['recall_low'],0)
        ci=bootstrap(domains,y,a,b,500)
        self.assertEqual(ci,bootstrap(domains,y,a,b,500))
        self.assertEqual(ci['recall_low'],-1)
        self.assertEqual(ci['recall_high'],1)
