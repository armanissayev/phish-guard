import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from data import HERE, digest, feature_arrays, identity
from operating import robustness
from source_context import local_case, scan_source, source_fold

spec = importlib.util.spec_from_file_location('phase4_reviewed', HERE.parent/'phase4/evaluate.py')
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)


class SourceIsolationTests(unittest.TestCase):
    def test_full_file_domain_purge_in_both_modes(self):
        urls = [f'https://d{i}.test/' for i in range(250)]
        pool = pd.DataFrame([dict(url=u,key=identity(u)[0],domain=identity(u)[1],
                                  mask=1 if i==0 else 2,y=i%2) for i,u in enumerate(urls)])
        arrays = feature_arrays(urls)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'source.csv'
            with path.open('w',newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['url','type'])
                writer.writerow([urls[0],'legitimate'])
                writer.writerow(['ftp://d1.test/path','phishing'])
                writer.writerow(['http://d2.test:bad/path','phishing'])
                writer.writerow([urls[3],'legitimate'])
            with patch('source_context.pinned_source',return_value=path):
                for smoke in (True,False):
                    parts,_,_,_,audit = source_fold(pool,arrays,1,smoke)
                    ids = np.concatenate(list(parts.values()))
                    self.assertFalse(set(pool.domain.iloc[ids]) & {f'd{i}.test' for i in range(4)})
                    self.assertEqual(audit['raw_held_domains'],4)
                    self.assertTrue(all(audit[role+'_raw_domain_overlap']==0 for role in parts))

    def test_source_specific_spelling_and_features(self):
        pooled='http://example.org'
        local='http://example.org:80/'
        key,domain,_=identity(pooled)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'source.csv'
            path.write_text(f'url,type\n{local},legitimate\n{local}#second,legitimate\n')
            domains,spellings=scan_source(path,{key})
        frame=pd.DataFrame([dict(url=pooled,key=key,domain=domain)])
        row,arrays,n=local_case(frame,feature_arrays([pooled]),np.array([0]),spellings)
        self.assertEqual((n,row.url.item(),domains),(1,local,{domain}))
        for a,b in zip(arrays,feature_arrays([local]),strict=True):
            np.testing.assert_array_equal(a,b)
        self.assertFalse(np.array_equal(arrays[1],feature_arrays([pooled])[1]))

    def test_protocol_groups_enter_worst_recall_only(self):
        frame=pd.DataFrame(dict(domain=['h','s','a','b','c','d'],y=[1,1,1,1,0,0],
                                mask=[1]*6,scheme=['http','https','https','https','http','https']))
        row=robustness(frame,np.array([0,1,1,1,0,0]),.5,support=1)
        self.assertEqual(row['macro_recall'],.75)
        self.assertEqual(row['worst_recall'],0.)


class CustodyTests(unittest.TestCase):
    def test_entire_operating_rule_is_pinned(self):
        registered=evaluator.verify()
        for field,new in [('policy','T5'),('cutoffs',[]),('parameters',{'slope':0.,'intercept':0.})]:
            with self.subTest(field=field),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                (root/'candidate.json').write_text(json.dumps(dict(registered,**{field:new})))
                with patch.object(evaluator,'HERE',root),self.assertRaisesRegex(ValueError,'registered'):
                    evaluator.verify()

    def test_timestamp_after_parsing_and_both_window_bounds(self):
        frame=pd.DataFrame(dict(url=['https://example.org','https://example.net'],y=[0,1],
            source='fixture',source_record=['1','2'],label_quality='adjudicated',sampling_weight=1,
            observed_at=['2027-01-01','2027-02-01']))
        start,end=date(2027,1,1),date(2027,2,1)
        self.assertEqual(len(evaluator.verify_packet(frame,start,set(),end)),2)
        for invalid in ('NaT','2026-12-31','2027-02-02'):
            with self.subTest(invalid=invalid),self.assertRaises(ValueError):
                evaluator.verify_packet(frame.assign(observed_at=['2027-01-01',invalid]),start,set(),end)

    def test_sources_require_approved_lineage_and_pinned_frame_records(self):
        registry=json.loads((evaluator.HERE/'source_registry.json').read_text())
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'frame-a.csv'
            path.write_text('source,source_record\nprovider-a,001\n')
            fingerprint=digest(path)
            manifest={'registered_frames':{'frame-a':fingerprint}}
            with self.assertRaises(ValueError):
                evaluator.registered_frames(manifest,registry)
            entry=dict(source_id='provider-a',upstream_source_ids=['provider-a'],sampling_frame_sha256=fingerprint)
            reg=dict(registry,independent_sources=['provider-a'],approved_frames={'frame-a':entry})
            for prior in ('Common Crawl','common-crawl','dataset1.csv','cc-main-2026-47','phishtank'):
                with self.subTest(prior=prior),self.assertRaises(ValueError):
                    evaluator.registered_frames(manifest,dict(reg,independent_sources=['provider-a',prior]))
            foreign=dict(entry,upstream_source_ids=['commoncrawl'])
            with self.assertRaises(ValueError):
                evaluator.registered_frames(manifest,dict(reg,approved_frames={'frame-a':foreign}))
            with self.assertRaises(ValueError):
                evaluator.registered_frames({'registered_frames':{'frame-a':'0'*64}},reg)
            frames=evaluator.registered_frames(manifest,reg)
            rows=pd.DataFrame([dict(sampling_frame_id='frame-a',source='provider-a',source_record='001')])
            evaluator.verify_frame_membership(rows,frames,path.parent)
            for field,value in [('source','other'),('source_record','999'),('sampling_frame_id','OTHER')]:
                with self.subTest(field=field),self.assertRaises(ValueError):
                    evaluator.verify_frame_membership(rows.assign(**{field:value}),frames,path.parent)
            path.write_text('source,source_record\nprovider-a,999\n')
            with self.assertRaises(ValueError):
                evaluator.verify_frame_membership(rows,frames,path.parent)
