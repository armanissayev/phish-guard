import gzip
import hashlib
import json
import lzma
import subprocess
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
import inventory
import run_validation as run
from common import read_json, digest
from handoff import COLUMNS, read_handoff
from inventory import cache_content_digest, isolation_identity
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
        self.base = Path(self.tmp.name)
        self.root = self.base / 'private'
        self.root.mkdir()
        self.out = self.base / 'handoff'
        self.signing_key = self.base / 'fixture_key'
        self.signers = self.base / 'allowed_signers'
        subprocess.run(['ssh-keygen','-q','-t','ed25519','-N','','-f',str(self.signing_key)], check=True)
        public = self.signing_key.with_suffix('.pub').read_text()
        self.signers.write_text('operator ' + public)
        for folder in ('evidence','frames'): (self.root/folder).mkdir()
        self.now=datetime(2027,2,1,tzinfo=timezone.utc)
        self.plan=dict(version='synthetic-qa',study='phishguard-phase4',sampling_sha256=digest(HERE/'sampling.json'),
            model_manifest_sha256=digest(HERE/'FROZEN_MODEL_MANIFEST.json'),authorized_at='2026-12-20T00:00:00Z',
            custodian='operator',signers_sha256=digest(self.signers),authorization_ref='fixture only',reviewers=dict(first='alice',second='bob',arbiter='carol'),
            registered_start='2027-01-01',registered_end='2027-01-07',frame_ids=['fixture'],source_releases={
                'fixture':dict(source_id='lab',release='fixture-v1',rights='synthetic',acquisition='test',
                               lineage_evidence='test',upstream_source_ids=['lab'])})
        self.save('plan.json',self.plan)
        self.raw, self.catalog, self.review_rows = [], [], []
        for i in range(12):
            scheme = 'http' if i % 2 == 0 else 'https'
            url = f'{scheme}://s{i}.test' + ('/a/b' if i >= 4 else '/')
            self.add_record(str(i), url, c.LABELS[int(i < 8)])
        self.store_inputs()
        reg=dict(read_json(HERE/'source_registry.json'),independent_sources=['lab'],approved_frames={'fixture':
            dict(source_id='lab',release='fixture-v1',upstream_source_ids=['lab'],sampling_frame_sha256=digest(self.root/'frames/fixture.csv'))},
            locked_at='2027-01-09T00:00:00Z')
        self.save('registry.json',reg)
        self.plan_sha=digest(self.root/'plan.json');self.reg_sha=digest(self.root/'registry.json')
        self.save('registry_receipt.json',dict(registry_sha256=self.reg_sha,external_deposit_ref='synthetic'))
        for ctx in [patch.object(c,'verified_inventory',return_value=(set(),set(),set())),
                    patch.dict(c.SPEC,quotas=dict(http=4,https=4,phishing=4))]:
            ctx.start();self.addCleanup(ctx.stop)

    def save(self,name,obj):
        (self.root/name).write_text(json.dumps(obj))

    def add_record(self, record, url, label):
        observed = '2027-01-03T08:00:00Z'
        self.raw.append(dict(source='lab', source_record=record, url=url, observed_at=observed))
        refs = {}
        for kind in ['archive','corroboration']:
            value = f'{kind} {record} {url}'.encode()
            sha = hashlib.sha256(value).hexdigest()
            (self.root/'evidence'/sha).write_bytes(value)
            refs[kind + '_sha256'] = sha
            self.catalog.append(dict(sha256=sha, source='lab', source_record=record, url=url,
                frame_release='fixture-v1', origin_id=kind+'-provider', release='evidence-v1',
                object_type=kind, observed_at=observed, captured_at=observed, verified_at=observed,
                rights='fixture', deposit_ref='fixture/'+sha))
        for role in ['first','second']:
            self.review_rows.append(dict(source='lab',source_record=record,role=role,
                reviewer=self.plan['reviewers'][role],blinded='yes',label=label,confidence='high',
                rationale='fixture',evidence_at=observed,reviewed_at='2027-01-12T01:00:00Z',**refs))

    def store_inputs(self):
        pd.DataFrame(self.raw).to_csv(self.root/'frames/fixture.csv',index=False)
        pd.DataFrame(self.catalog).to_csv(self.root/'evidence_catalog.csv',index=False)
        self.reviews = pd.DataFrame(self.review_rows)
        self.reviews.to_csv(self.root/'reviews.csv',index=False)

    def pin_registry(self, registry):
        self.save('registry.json', registry)
        self.reg_sha = digest(self.root/'registry.json')
        self.save('registry_receipt.json',dict(registry_sha256=self.reg_sha,external_deposit_ref='synthetic'))

    def prepare(self):
        return c.prepare(self.root,self.plan_sha,self.reg_sha,self.now,True)

    def seal(self):
        c.seal_handoff(self.root,self.out,self.plan_sha,self.reg_sha,self.now,self.signing_key,self.signers)
        return digest(self.out/'seal.json')

    def test_sealed_end_to_end(self):
        # Include a nonselected adjudication and an unavailable first-pass binary vote.
        self.add_record('excluded','http://excluded.test/','uncertain')
        self.review_rows[0]['label']='uncertain'
        self.review_rows.append(dict(self.review_rows[1],role='arbiter',reviewer='carol'))
        self.store_inputs()
        registry=read_json(self.root/'registry.json')
        registry['approved_frames']['fixture']['sampling_frame_sha256']=digest(self.root/'frames/fixture.csv')
        self.pin_registry(registry)
        seal = self.seal()
        self.assertEqual(set(p.name for p in self.out.iterdir()), {'seal.json','seal.sig','packet.csv'})
        self.assertEqual(read_json(self.out/'seal.json')['private_files_sha256']['evidence_catalog.csv'],
                         digest(self.root/'evidence_catalog.csv'))
        self.root.rename(self.base/'custodian-only')
        packet = pd.read_csv(self.out/'packet.csv', keep_default_na=False)
        self.assertEqual(list(packet), COLUMNS)
        self.assertNotIn('http://excluded.test/', packet.url.tolist())
        self.assertNotIn('uncertain', packet.first_label.tolist())
        out=run.evaluate_seal(self.out,seal,self.plan_sha,self.reg_sha,self.now,self.signers,'operator')
        self.assertEqual(set(out['results']),{'0.01','0.05','0.1'})
        primary=out['results']['0.05']
        self.assertEqual(primary['groups']['all']['denominator'],12)
        self.assertEqual(primary['sensitivity']['first_label']['rows'],11)
        self.assertEqual(primary['sensitivity']['second_label']['rows'],12)
        json.dumps(out,allow_nan=False)
        (self.out/'packet.csv').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'Digest mismatch'):
            run.evaluate_seal(self.out,seal,self.plan_sha,self.reg_sha,self.now,self.signers,'operator')

    def test_scoring_clusters_mapped_ipv4_and_preserves_original_urls(self):
        urls = ['https://192.0.2.1/a', 'https://[::ffff:c000:201]/b']
        for i, url in enumerate(urls):
            self.add_record(f'ip-{i}', url, 'verified_phishing')
        self.store_inputs()
        registry = read_json(self.root/'registry.json')
        registry['approved_frames']['fixture']['sampling_frame_sha256'] = digest(self.root/'frames/fixture.csv')
        self.pin_registry(registry)
        with patch.dict(c.SPEC['quotas'], phishing=6):
            seal = self.seal()
            args = (self.out, seal, self.plan_sha, self.reg_sha, self.now, self.signers, 'operator')
            frame, _ = read_handoff(*args)
            pair = frame.loc[frame.url.isin(urls)]
            self.assertCountEqual(pair.url, urls)
            self.assertEqual(set(pair.domain), {'192.0.2.1'})
            with patch.object(run, 'predict', wraps=run.predict) as predict:
                primary = run.evaluate_seal(*args)['results']['0.05']
            scored_urls = list(predict.call_args_list[0].args[0])
            self.assertCountEqual(scored_urls, frame.url)
        self.assertEqual(primary['groups']['all']['denominator'], 14)
        self.assertEqual(primary['groups']['all']['domains'], 13)
        self.assertEqual(primary['sensitivity']['one_per_domain']['rows'], 13)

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

    def test_handoff_requires_trusted_signature(self):
        seal = self.seal()
        with self.assertRaisesRegex(ValueError, 'signature'):
            read_handoff(self.out,seal,self.plan_sha,self.reg_sha,self.now,self.signers,'someone-else')
        with self.assertRaisesRegex(ValueError, 'plan or registry'):
            read_handoff(self.out,seal,'0'*64,self.reg_sha,self.now,self.signers,'operator')
        path = self.out/'seal.json'
        path.write_bytes(path.read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'signature'):
            read_handoff(self.out,digest(path),self.plan_sha,self.reg_sha,self.now,self.signers,'operator')

    def test_binary_reviews_require_record_bound_evidence(self):
        path = self.root/'evidence_catalog.csv'
        path.rename(self.root/'catalog.saved')
        with self.assertRaises(FileNotFoundError):
            self.prepare()
        (self.root/'catalog.saved').rename(path)
        for field, value in [('url','http://wrong.test'),('source_record','other'),('observed_at','2027-01-04T00:00:00Z'),
                             ('frame_release','other'),('object_type','corroboration'),('rights',''),
                             ('verified_at','2027-01-13T00:00:00Z'),('captured_at','2000-01-01T00:00:00Z'),
                             ('origin_id','corroboration-provider')]:
            with self.subTest(field=field):
                table = pd.DataFrame(self.catalog)
                table.loc[0,field]=value
                table.to_csv(path,index=False)
                with self.assertRaises(ValueError):
                    self.prepare()
        pd.DataFrame(self.catalog).to_csv(path,index=False)
        self.reviews.loc[:,'archive_sha256']=self.reviews.iloc[0].archive_sha256
        self.reviews.to_csv(self.root/'reviews.csv', index=False)
        with self.assertRaisesRegex(ValueError,'differs from observation'):
            self.prepare()

    def test_conflicting_copy_quarantines_the_entire_key(self):
        self.add_record('conflict',self.raw[0]['url'],'conflicting')
        self.add_record('replacement','http://replacement.test/','adjudicated_benign')
        self.store_inputs()
        registry = read_json(self.root/'registry.json')
        registry['approved_frames']['fixture']['sampling_frame_sha256']=digest(self.root/'frames/fixture.csv')
        self.pin_registry(registry)
        selected, receipt = self.prepare()
        self.assertNotIn(self.raw[0]['url'],selected.url.tolist())
        self.assertEqual(receipt['sampling']['conflicting_keys'],1)
        self.assertEqual(receipt['sampling']['conflicting_rows'],2)
        self.assertEqual(receipt['labels']['final_categories']['conflicting'],1)

    def test_full_registry_chronology_precedes_filtering(self):
        registry = read_json(self.root/'registry.json')
        late = dict(self.raw[0], source_record='late', observed_at='2027-01-20T00:00:00Z')
        for frame_id in ['unselected','fixture']:
            with self.subTest(frame=frame_id):
                path = self.root/'frames'/(frame_id+'.csv')
                pd.DataFrame((self.raw if frame_id=='fixture' else [])+[late]).to_csv(path,index=False)
                registry['approved_frames'][frame_id]=dict(registry['approved_frames']['fixture'],
                                                          sampling_frame_sha256=digest(path))
                self.pin_registry(registry)
                with self.assertRaisesRegex(ValueError,'registry lock'):
                    self.prepare()
                registry['approved_frames'].pop(frame_id)

    def test_reviews_wait_for_window_close(self):
        registry = read_json(self.root/'registry.json')
        registry['locked_at']='2027-01-04T00:00:00Z'
        self.pin_registry(registry)
        self.reviews['reviewed_at']='2027-01-07T23:59:59Z'
        self.reviews.to_csv(self.root/'reviews.csv',index=False)
        with self.assertRaisesRegex(ValueError,'review chronology'):
            self.prepare()

    def test_release_is_registered_for_each_selected_frame(self):
        registry = read_json(self.root/'registry.json')
        entry = registry['approved_frames']['fixture']
        del entry['release']
        for missing in [True,False]:
            if not missing:
                entry['release']='other-release'
            self.pin_registry(registry)
            with self.assertRaisesRegex(ValueError,'Source release'):
                self.prepare()

    def test_reviewer_and_custodian_aliases_are_rejected(self):
        for alias in ['alice ', 'ALICE','operator']:
            self.plan['reviewers']['second']=alias
            self.save('plan.json',self.plan)
            self.plan_sha=digest(self.root/'plan.json')
            self.reviews.loc[self.reviews.role=='second','reviewer']=alias
            self.reviews.to_csv(self.root/'reviews.csv',index=False)
            with self.assertRaisesRegex(ValueError,'Reviewer separation'):
                self.prepare()


class IsolationRegression(unittest.TestCase):
    def test_cache_hash_survives_recompression(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            here = root/'phase4'
            for folder in ['cache','inputs','configs','phase4/datasets','phase3/work/debian']:
                (root/folder).mkdir(parents=True)
            path = root/'cache/cohort.csv.gz'
            data = b'url,y\nhttps://example.test/,0\n'
            path.write_bytes(gzip.compress(data,mtime=1))
            cached, raw = cache_content_digest(path), digest(path)
            provider = root/'inputs/provider.csv.gz'
            provider.write_bytes(path.read_bytes())
            (root/'configs/historical_sources.json').write_text(json.dumps({'files':{provider.name:raw}}))
            packages = root/'phase3/work/debian/Packages.xz'
            packages.write_bytes(lzma.compress(b''))
            with patch.multiple(inventory,HERE=here,COHORTS=['cohort'],PACKAGES_SHA=digest(packages)), \
                    patch.object(inventory,'capture_records',return_value=[]):
                sets, report = inventory.build()
                (here/'datasets/exclusion_registry.json').write_text(json.dumps(report))
                path.write_bytes(gzip.compress(data,mtime=2))
                self.assertEqual(cached,cache_content_digest(path))
                self.assertNotEqual(raw,digest(path))
                self.assertEqual(sets,inventory.verified_inventory())
                provider.write_bytes(path.read_bytes())
                with self.assertRaisesRegex(ValueError,'Historical source changed'):
                    inventory.verified_inventory()
                provider.write_bytes(gzip.compress(data,mtime=1))
                path.write_bytes(gzip.compress(data.replace(b',0',b',1'),mtime=2))
                with self.assertRaisesRegex(ValueError,'exclusion inventory changed'):
                    inventory.verified_inventory()

    def test_ipv6_aliases_share_exclusion_key_cap_and_cluster(self):
        for alias in ['0xc0000201', '3221225985', '0300.0.2.1', '192.0.513']:
            self.assertEqual(isolation_identity('http://' + alias), isolation_identity('http://192.0.2.1'))
        a = 'https://[2001:db8::1]/'
        b = 'https://[2001:0db8:0000:0000:0000:0000:0000:0001]/'
        self.assertEqual(isolation_identity(a), isolation_identity(b))
        rows = pd.DataFrame([dict(url=url,source='lab',source_record=str(i),sampling_frame_id='fixture',
            observed_at='2027-01-01T12:00:00Z') for i,url in enumerate([a,b+'a',b+'b'])])
        plan = dict(registered_start='2027-01-01',registered_end='2027-01-02')
        k,d,_ = isolation_identity(a)
        kept,stats=c.eligible(rows,plan,({c.token(a)},{c.token(k)},{d}))
        self.assertTrue(kept.empty)
        self.assertEqual(stats['domain_matches'],3)
        available,_=c.eligible(rows,plan,(set(),set(),set()))
        self.assertEqual(available.domain.nunique(),1)
        selected=available.assign(y=1,final_label='verified_phishing')
        with self.assertRaisesRegex(ValueError,'domain cap'):
            c.sample(selected,dict(http=0,https=0,phishing=3))
        self.assertEqual(available.url.tolist(),rows.url.tolist())

    def test_ipv4_and_mapped_ipv6_exclude_each_other(self):
        hosts = ['192.0.2.1', '[::ffff:192.0.2.1]', '[0:0:0:0:0:ffff:c000:0201]']
        plan = dict(registered_start='2027-01-01', registered_end='2027-01-02')
        for previous in hosts:
            with self.subTest(historical=previous):
                historical = f'https://{previous}:8443/a?q=1'
                key, domain, _ = isolation_identity(historical)
                exclusions = ({c.token(historical)}, {c.token(key)}, {domain})
                urls = [f'https://{host}:8443/a?q=1' for host in hosts]
                urls += [f'http://{host}/other' for host in hosts]
                control = 'http://[2001:db8::c000:201]/other'
                rows = pd.DataFrame([dict(url=url, source='lab', source_record=str(i),
                    sampling_frame_id='fixture', observed_at='2027-01-01T12:00:00Z')
                    for i, url in enumerate([*urls, control])])
                kept, counts = c.eligible(rows, plan, exclusions)
                self.assertEqual(kept.url.tolist(), [control])
                self.assertEqual(counts['normalized_matches'], 3)
                self.assertEqual(counts['domain_matches'], 6)

    def test_mapped_ipv4_shares_the_cross_stratum_cap(self):
        urls = ['http://192.0.2.1/a/b', 'https://[::ffff:192.0.2.1]/c/d', 'http://192.0.2.1/e']
        rows = pd.DataFrame([dict(url=url, source='lab', source_record=str(i),
            sampling_frame_id='fixture', observed_at='2027-01-01T12:00:00Z')
            for i, url in enumerate(urls)])
        rows['y'] = [0, 0, 1]
        rows['final_label'] = ['adjudicated_benign', 'adjudicated_benign', 'verified_phishing']
        plan = dict(registered_start='2027-01-01', registered_end='2027-01-02')
        reviewed, _ = c.eligible(rows, plan, (set(), set(), set()))
        with self.assertRaisesRegex(ValueError, 'domain cap'):
            c.sample(reviewed, dict(http=1, https=1, phishing=1))

    def test_pairs_only_replace_the_explicit_outer_scheme(self):
        urls=['http:/left.test/?x=https://nested.test/path','https:/right.test/?x=https://nested.test/path',
              'HTTP://same.test:80/a?q=x','https://same.test:80/a?q=x','https://same.test/a?q=x']
        frame=pd.DataFrame(dict(url=urls,scheme=[identity(u)[2] for u in urls],utc_month=['2027-01']*len(urls)))
        out=run.protocol_pairs(frame,run.load(),0.612625312528779)
        self.assertEqual(out['observed_http_to_https']['pairs'],1)
        self.assertEqual(out['observed_http_to_https']['equal_candidate_vectors'],1)
        self.assertEqual(out['synthetic_switch_no_label_inference']['pairs'],3)
