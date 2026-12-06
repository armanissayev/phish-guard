import hashlib
import json
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import custody as c
import run_validation as run
from common import read_json, digest
from data import identity
from evaluation import bootstrap
from frozen import HERE, verify_files
from statistics4 import metrics, paired_rates, interval, targets, impact


class Statistics(unittest.TestCase):
    def test_weighted_counts_and_undefined(self):
        m=metrics([1,1,0,0],[.9,.1,.8,.2],[1,0,1,0],[2,1,3,4])
        self.assertEqual(m['raw_counts'],dict(tp=1,tn=1,fp=1,fn=1))
        self.assertAlmostEqual(m['recall'],2/3);self.assertAlmostEqual(m['fpr'],3/7)
        self.assertEqual(m['weighted_counts']['tn'],4)
        single=metrics([0],[.2],[False])
        for k in ['recall','precision','ap','roc_auc','f1']: self.assertIsNone(single[k])
        with self.assertRaises(ValueError): metrics([0],[.1],[0],[-1])

    def test_paired_mixed_clusters(self):
        domain=np.array(['a','a','b','c','d','e'])
        y=np.array([1,0,0,1,0,1]);a=np.array([0,1,0,0,0,1]);b=np.array([1,0,1,1,0,1])
        ref=bootstrap(domain,y,a,b,10000,42)
        v=paired_rates(domain,y,a,b)
        for n,col in [('recall',4),('fpr',5)]:
            self.assertEqual(interval(v[:,col])['bounds'],[ref[n+'_low'],ref[n+'_high']])

    def test_threshold_equality_and_ni_boundary(self):
        from operating import apply
        config=verify_files(read_json(HERE/'FROZEN_MODEL_MANIFEST.json'))
        t=config['cutoffs'][1]['t']
        np.testing.assert_array_equal(np.array([np.nextafter(t,0),t,np.nextafter(t,1)])>=t,[False,True,True])
        self.assertAlmostEqual(apply([.5],'platt',config['parameters'])[0],1/(1+np.exp(-config['parameters']['intercept'])))
        row=dict(candidate=dict(fpr=.05,recall=.70),delta_fpr=.02,intervals={
            k:dict(bounds=v) for k,v in [('delta_recall',[-.02,.01]),('candidate_fpr',[.01,.07]),
                       ('candidate_recall',[.60,.79]),('delta_fpr',[-.01,.04])]})
        groups=dict(all=row,http=row,https=row)
        self.assertFalse(targets(groups)['joint_pass'])
        row['intervals']['delta_recall']['bounds'][0]=np.nextafter(-.02,1)
        self.assertTrue(targets(groups)['joint_pass'])

    def test_impact(self):
        r=impact(.001,.7,.05)
        self.assertAlmostEqual(r['tp'],70);self.assertAlmostEqual(r['fp'],4995)
        self.assertAlmostEqual(r['precision'],70/5065)
        self.assertIsNone(impact(.001,0,0)['precision'])

    def test_population_exclusions(self):
        u='https://EXAMPLE.org:443/a#x'
        self.assertEqual(identity(u)[1],identity('http://a.example.org/q')[1])
        f=pd.DataFrame([dict(source='s',source_record=str(i),sampling_frame_id='f',url=url,observed_at=at)
            for i,(url,at) in enumerate([(u,'2027-01-01T10:00:00Z'),('https://b.test','2026-01-01T10:00:00Z')])])
        d,stats=c.eligible(f,dict(registered_start='2027-01-01',registered_end='2027-01-02'),
                           ({c.token(u)},{c.token(identity(u)[0])},{'example.org'}))
        self.assertTrue(d.empty)
        self.assertEqual([stats[s] for s in ['exact_matches','normalized_matches','domain_matches','removed_time']],[1]*4)


class SyntheticCustody(unittest.TestCase):
    """Fabricated .test identifiers and review attestations exercise software only."""
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        for folder in ('evidence','frames'): (self.root/folder).mkdir()
        self.now=datetime(2027,2,1,tzinfo=timezone.utc)
        self.plan=dict(version='synthetic-qa',study='phishguard-phase4',sampling_sha256=digest(HERE/'sampling.json'),
            model_manifest_sha256=digest(HERE/'FROZEN_MODEL_MANIFEST.json'),authorized_at='2026-12-20T00:00:00Z',
            custodian='operator',authorization_ref='fixture only',reviewers=dict(first='alice',second='bob',arbiter='carol'),
            registered_start='2027-01-01',registered_end='2027-01-07',frame_ids=['fixture'],source_releases={
                'fixture':dict(source_id='lab',release='fixture-v1',rights='synthetic',acquisition='test',
                               lineage_evidence='test',upstream_source_ids=['lab'])})
        self.save('plan.json',self.plan)
        refs=[]
        for value in (b'fixture capture',b'fixture corroboration'):
            sha=hashlib.sha256(value).hexdigest()
            (self.root/'evidence'/sha).write_bytes(value);refs.append(sha)
        raw=[];reviews=[]
        for i in range(12):
            scheme='http' if i%2==0 else 'https'
            url=f'{scheme}://s{i}.test'+('/a/b' if i>=4 else '/')
            raw.append(dict(source='lab',source_record=str(i),url=url,observed_at='2027-01-03T08:00:00Z'))
            for role in ('first','second'):
                reviews.append(dict(source='lab',source_record=str(i),role=role,reviewer=self.plan['reviewers'][role],
                    blinded='yes',label=c.LABELS[int(i<8)],confidence='high',rationale='fixture',archive_sha256=refs[0],
                    corroboration_sha256=refs[1],evidence_at='2027-01-03T08:00:00Z',reviewed_at='2027-01-12T01:00:00Z'))
        pd.DataFrame(raw).to_csv(self.root/'frames/fixture.csv',index=False)
        self.reviews=pd.DataFrame(reviews)
        self.reviews.to_csv(self.root/'reviews.csv',index=False)
        reg=dict(read_json(HERE/'source_registry.json'),independent_sources=['lab'],approved_frames={'fixture':
            dict(source_id='lab',upstream_source_ids=['lab'],sampling_frame_sha256=digest(self.root/'frames/fixture.csv'))},
            locked_at='2027-01-09T00:00:00Z')
        self.save('registry.json',reg)
        self.plan_sha=digest(self.root/'plan.json');self.reg_sha=digest(self.root/'registry.json')
        self.save('registry_receipt.json',dict(registry_sha256=self.reg_sha,external_deposit_ref='synthetic'))
        for ctx in [patch.object(c,'verified_inventory',return_value=(set(),set(),set())),
                    patch.dict(c.SPEC,quotas=dict(http=4,https=4,phishing=4))]:
            ctx.start();self.addCleanup(ctx.stop)

    def save(self,name,obj):
        (self.root/name).write_text(json.dumps(obj))

    def test_sealed_end_to_end(self):
        frame,stats=c.prepare(self.root,self.plan_sha,self.reg_sha,self.now,True)
        (self.root/'packet.csv').write_bytes(c.packet_bytes(frame))
        files={name:digest(self.root/name) for name in ('plan.json','registry.json','registry_receipt.json','reviews.csv','packet.csv')}
        self.save('seal.json',dict(state='sealed',version=self.plan['version'],files=files,summary=stats,
                  model_manifest_sha256=self.plan['model_manifest_sha256'],sealed_at=self.now.isoformat()))
        seal=digest(self.root/'seal.json')
        out=run.evaluate_seal(self.root,seal,self.plan_sha,self.reg_sha,self.now)
        self.assertEqual(set(out['results']),{'0.01','0.05','0.1'})
        self.assertEqual(out['results']['0.05']['groups']['all']['denominator'],12)
        json.dumps(out,allow_nan=False)
        (self.root/'packet.csv').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'Digest mismatch'): run.evaluate_seal(self.root,seal,self.plan_sha,self.reg_sha,self.now)

    def test_window_and_review_separation(self):
        with self.assertRaisesRegex(ValueError,'not closed'):
            c.configuration(self.root,self.plan_sha,self.reg_sha,datetime(2026,12,6,tzinfo=timezone.utc))
        self.reviews.loc[0,'reviewer']='bob';self.reviews.to_csv(self.root/'reviews.csv',index=False)
        with self.assertRaisesRegex(ValueError,'assignment'):
            c.prepare(self.root,self.plan_sha,self.reg_sha,self.now,True)

    def test_blinded_disagreement_needs_resolution(self):
        self.reviews.loc[0,'label']='uncertain'
        self.reviews.to_csv(self.root/'reviews.csv',index=False)
        with self.assertRaisesRegex(ValueError,'Unresolved'):
            c.prepare(self.root,self.plan_sha,self.reg_sha,self.now,True)

    def test_manifest_and_evidence_integrity(self):
        with self.assertRaisesRegex(ValueError,'Digest mismatch'):
            c.configuration(self.root,'0'*64,self.reg_sha,self.now)
        (self.root/'evidence'/self.reviews.iloc[0].archive_sha256).write_bytes(b'wrong')
        with self.assertRaisesRegex(ValueError,'Digest mismatch'):
            c.prepare(self.root,self.plan_sha,self.reg_sha,self.now,True)
