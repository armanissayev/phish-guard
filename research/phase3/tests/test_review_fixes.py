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
from smoke_data import prepare_smoke

spec = importlib.util.spec_from_file_location('phase4_reviewed', HERE.parent/'phase4/evaluate.py')
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)


class SourceIsolationTests(unittest.TestCase):
    def test_old_smoke_cache_requires_global_screening(self):
        from external import check_freeze
        from integrity import cached_inputs
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'smoke'
            (out/'work').mkdir(parents=True)
            (out/'results').mkdir()
            hashes = {}
            for name in ('pool.pkl','domain_sources.pkl','lex.npy','inv.npy'):
                path = out/'work'/name
                path.write_bytes(b'old cache')
                hashes[name] = digest(path)
            (out/'results/cache_hashes.json').write_text(json.dumps(hashes))
            (out/'results/population.json').write_text(json.dumps({'smoke':True, 'global_conflicts':0}))
            with self.assertRaisesRegex(ValueError, 'global conflict screening'):
                cached_inputs(out)
            (out/'configs').mkdir()
            (out/'configs/freeze.json').write_text(json.dumps({'population':{'rows':2}}))
            (out/'results/population.json').write_text(json.dumps({'rows':1}))
            with self.assertRaisesRegex(ValueError, 'different population'):
                check_freeze(out, [42])

    def test_smoke_quarantines_unsampled_within_and_cross_source_conflicts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder in ('results', 'work'):
                (root/folder).mkdir()
            inputs = [
                [('https://cross.test/a','legitimate')],
                [('https://keep.test','phishing'), ('https://CROSS.test:443/a#alias','phishing')],
                [('http://within.test','phishing'), ('http://within.test/#alias','legitimate')],
                [('https://KEEP.test:443/#again','phishing')],
            ]
            inputs[2].extend([('https://between.test','legitimate')] * 35)
            inputs[2].append(('https://position37.test','legitimate'))
            paths = {}
            for source, records in enumerate(inputs, 1):
                path = root/f'dataset{source}.csv'
                with path.open('w', newline='') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(['url','type'])
                    writer.writerows(records)
                paths[source] = path
            with patch('smoke_data.pinned_source', side_effect=paths.__getitem__):
                prepare_smoke(root)
            pool = pd.read_pickle(root/'work/pool.pkl')
            self.assertEqual(list(pool[['key','mask','y']].itertuples(index=False, name=None)),
                             [('https://keep.test/', 10, 1), ('https://position37.test/', 4, 0)])
            report = json.loads((root/'results/population.json').read_text())
            self.assertEqual((report['global_conflicts'], report['sampled_conflicts_excluded']), (2, 2))
            self.assertEqual(report['pool_sha256'], digest(root/'work/pool.pkl'))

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
    @staticmethod
    def write_frame(directory, name, records):
        path = directory/(name+'.csv')
        pd.DataFrame(records).to_csv(path, index=False)
        source = records[0]['source']
        return dict(source_id=source, upstream_source_ids=[source], sampling_frame_sha256=digest(path))

    def test_manifest_naming_one_frame_still_checks_other_approved_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = dict(source='provider', source_record='001', url='https://example.org/',
                       observed_at='2027-01-01T10:00:00Z')
            approved = {}
            registry = dict(historical_sources={}, independent_sources=['provider'], approved_frames=approved)

            approved['first'] = self.write_frame(root, 'first', [row])
            for change in (dict(url='https://example.org:443/'),
                           dict(observed_at='2027-01-01T10:00:00.000000001Z')):
                other = dict(row, **change)
                approved['second'] = self.write_frame(root, 'second', [other])
                for selected, observation in [('first', row), ('second', other)]:
                    manifest = {'registered_frames': {selected: approved[selected]['sampling_frame_sha256']}}
                    packet = pd.DataFrame([dict(observation, sampling_frame_id=selected)])
                    with self.subTest(change=change, selected=selected), self.assertRaisesRegex(ValueError, 'across frames'):
                        observations = evaluator.registered_observations(manifest, registry, root)
                        evaluator.verify_frame_membership(packet, observations)

            approved['second'] = self.write_frame(root, 'second', [dict(row, observed_at='2027-01-01T05:00:00-05:00')])
            manifest = {'registered_frames': {'first': approved['first']['sampling_frame_sha256']}}
            observations = evaluator.registered_observations(manifest, registry, root)
            packet = pd.DataFrame([dict(row, sampling_frame_id='first')])
            evaluator.verify_frame_membership(packet, observations)
            with self.assertRaisesRegex(ValueError, 'approved frame'):
                evaluator.verify_frame_membership(packet.assign(sampling_frame_id='second'), observations)
            (root/'second.csv').write_text('changed')
            with self.assertRaisesRegex(ValueError, 'bytes differ'):
                evaluator.registered_observations(manifest, registry, root)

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
            observed_at=['2027-01-01T00:00:00Z','2027-02-01T23:59:59Z']))
        start,end=date(2027,1,1),date(2027,2,1)
        self.assertEqual(len(evaluator.verify_packet(frame,start,set(),end)),2)
        for invalid in ('NaT','2027-01-02','2027-01-02T12:00:00',
                        '2027-01-01T00:00:00+01:00','2027-02-01T23:59:59-01:00'):
            with self.subTest(invalid=invalid),self.assertRaises(ValueError):
                evaluator.verify_packet(frame.assign(observed_at=[frame.observed_at[0],invalid]),start,set(),end)

    def test_sources_require_approved_lineage_and_pinned_frame_records(self):
        registry=json.loads((evaluator.HERE/'source_registry.json').read_text())
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'frame-a.csv'
            path.write_text('source,source_record,url,observed_at\nprovider-a,001,https://example.org/a,2027-01-01T00:00:00Z\n')
            fingerprint=digest(path)
            manifest={'registered_frames':{'frame-a':fingerprint}}
            with self.assertRaises(ValueError):
                evaluator.registered_observations(manifest,registry,path.parent)
            entry=dict(source_id='provider-a',upstream_source_ids=['provider-a'],sampling_frame_sha256=fingerprint)
            reg=dict(registry,independent_sources=['provider-a'],approved_frames={'frame-a':entry})
            for prior in ('Common Crawl','common-crawl','dataset1.csv','cc-main-2026-47','phishtank'):
                with self.subTest(prior=prior),self.assertRaises(ValueError):
                    evaluator.registered_observations(manifest,dict(reg,independent_sources=['provider-a',prior]),path.parent)
            foreign=dict(entry,upstream_source_ids=['commoncrawl'])
            with self.assertRaises(ValueError):
                evaluator.registered_observations(manifest,dict(reg,approved_frames={'frame-a':foreign}),path.parent)
            with self.assertRaises(ValueError):
                evaluator.registered_observations({'registered_frames':{'frame-a':'0'*64}},reg,path.parent)
            observations=evaluator.registered_observations(manifest,reg,path.parent)
            rows=pd.DataFrame([dict(sampling_frame_id='frame-a',source='provider-a',source_record='001',
                                    url='https://example.org/a',observed_at='2026-12-31T19:00:00-05:00')])
            evaluator.verify_frame_membership(rows,observations)
            for field,value in [('source','other'),('source_record','999'),('sampling_frame_id','OTHER'),
                                ('url','https://example.org:443/a'),('url','https://example.net/b'),
                                ('observed_at','2027-01-01T00:00:00.000000001Z')]:
                with self.subTest(field=field),self.assertRaises(ValueError):
                    evaluator.verify_frame_membership(rows.assign(**{field:value}),observations)
            path.write_text('source,source_record\nprovider-a,999\n')
            with self.assertRaises(ValueError):
                evaluator.registered_observations(manifest,reg,path.parent)

    def test_source_record_cannot_be_reused_or_rebound_across_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = dict(source='provider', source_record='001', url='https://example.org/',
                       observed_at='2027-01-01T10:00:00Z')
            frames = {name: self.write_frame(root, name, [row]) for name in ('first','second')}
            registry = dict(historical_sources={}, independent_sources=['provider','other-provider'], approved_frames=frames)

            def check(packet):
                manifest = {'registered_frames': {name: entry['sampling_frame_sha256'] for name, entry in frames.items()}}
                evaluator.verify_frame_membership(packet, evaluator.registered_observations(manifest, registry, root))

            packet = pd.DataFrame([dict(row, sampling_frame_id='first')])
            check(packet)
            for frame_id in frames:
                reused = pd.concat([packet, packet.assign(sampling_frame_id=frame_id, url='https://example.net/')])
                with self.subTest(reuse=frame_id), self.assertRaisesRegex(ValueError, 'more than once'):
                    check(reused)
            for change in (dict(url='https://example.net/'), dict(observed_at='2027-01-01T10:00:01Z')):
                frames['second'] = self.write_frame(root, 'second', [dict(row, **change)])
                with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'across frames'):
                    check(packet)
            frames['second'] = self.write_frame(root, 'second', [row, row])
            with self.assertRaisesRegex(ValueError, 'Invalid source records'):
                check(packet)
            other = dict(row, source='other-provider', url='https://example.net/')
            frames['second'] = self.write_frame(root, 'second', [other])
            check(pd.concat([packet,pd.DataFrame([dict(other,sampling_frame_id='second')])]))
