"""Integration checks over the committed evidence and any fitted local artifacts."""
import os
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import ROOT, digest, fingerprint, read_json, separated
from audit import REFERENCE
from reports import replay_evidence, report
from reproducibility.snapshot import capture_records, monthly_records

OUT = Path(os.environ.get('PHISHGUARD_RESEARCH_OUT',ROOT/'research'))


class EvidenceTests(unittest.TestCase):
    def test_production_model_hashes(self):
        ref = read_json(ROOT/'research/configs/historical_sources.json')
        for filename,sha in ref['models'].items():
            folder = 'candidates' if filename.endswith('.ubj') else 'models'
            self.assertEqual(digest(ROOT/'backend'/folder/filename), sha)

    def test_archived_cohorts(self):
        expected=read_json(ROOT/'research/configs/historical_sources.json')['monthly_cohort_hashes']
        groups={}
        for name,records in monthly_records():
            groups[name]={d for d,r in records}
            self.assertEqual(fingerprint(json.dumps([r for d,r in records],ensure_ascii=True)),expected[name])
        for design in ('expanded','pilot'):
            separated(groups[design+'10'],groups[design+'11'])

    def test_archived_crawl_pairs(self):
        for row in capture_records():
            self.assertEqual(row['http'][7:],row['https'][8:])
            self.assertEqual(row['http_capture'][:6],row['https_capture'][:6])
            self.assertIn(row['evidence'],('redirect','page'))

    def test_principal_baseline_counts(self):
        results=read_json(OUT/'results/baseline_metrics.json')
        full = not read_json(OUT/'reproducibility/manifest.json')['smoke']
        self.assertEqual(set(results), set(REFERENCE))
        for name,r in results.items():
            measured = [r[k] for k in ('tp','fp','tn','fn')]
            self.assertEqual(r['reference_counts'], REFERENCE[name])
            self.assertEqual(measured == r['reference_counts'],r['exact_match'])
            if full:
                self.assertEqual(measured,r['reference_counts'])

    def test_frozen_thresholds_on_each_benchmark(self):
        path=OUT/'results/ablation_metrics.csv'
        if not path.exists():
            self.skipTest('Run evaluate first')
        data=pd.read_csv(path)
        primary=data.query("group=='all' and policy=='validation_frozen'")
        for (_,_,b),g in primary.groupby(['seed','model','validation_fpr_budget']):
            self.assertEqual(g.threshold.nunique(),1)
            self.assertLessEqual(g[g.cohort=='validation'].fpr.item(),b+1e-12)
            self.assertTrue(set(g.cohort)=={'validation','phresh','pilot10','pilot11','expanded10','expanded11'})

    def test_membership_labels_match_available_evidence(self):
        data = pd.read_csv(OUT/'results/ablation_metrics.csv')
        smoke = read_json(OUT/'reproducibility/manifest.json')['smoke']
        self.assertNotIn('unseen_available_training', set(data.group))
        for (cohort, name), rows in data.groupby(['cohort','model']):
            expected = 'outside_four_source_files'
            if cohort == 'validation':
                expected = ('shipped_training_membership_unknown' if name in ('XGBoost','SVM','LR','ensemble')
                            else 'held_out_from_fit')
                if smoke and name == 'candidate':
                    expected = 'archived_candidate_membership_unverified'
            self.assertEqual(set(rows.training_membership), {expected})
            self.assertEqual(len(rows[rows.group == expected]), len(rows[rows.group == 'all']))

    def test_supplemental_fits_match_split_manifest(self):
        splits = read_json(OUT/'reproducibility/manifest.json')['splits']
        for key, split_info in splits.items():
            seed, side = key.split('/')
            if seed == '42':
                continue
            for name in 'ABCDE':
                run = read_json(OUT/'artifacts'/f'{name}-{seed}.json')['run']
                self.assertEqual(run[side+'_indices_sha256'], split_info['indices_sha256'])
                self.assertEqual(run['domain_grouping'], 'canonical web authority v1')

    def test_october_cutoff_reused_in_november(self):
        audit = read_json(OUT/'results/baseline_metrics.json')
        for design in ('pilot','expanded'):
            october = audit[f'{design}10/XGBoost/october']['threshold']
            self.assertEqual(audit[f'{design}11/XGBoost/october']['threshold'], october)

    def test_overlapping_sample_views(self):
        overlap = pd.read_csv(OUT/'interpretability/sample_overlap.csv').set_index(['first','second'])
        self.assertEqual(overlap.at[('http','https'),'shared_rows'], 0)
        self.assertEqual(overlap.at[('phishing','benign'),'shared_rows'], 0)
        self.assertGreater(overlap.at[('http','phishing'),'shared_rows'], 0)
        if not read_json(OUT/'reproducibility/manifest.json')['smoke']:
            self.assertEqual(overlap.at[('http','phishing'),'shared_rows'], 28)

    def test_replay_evidence_tracks_independent_failures(self):
        audit = {key: dict(zip(('tp','fp','tn','fn'), counts, strict=True)) for key,counts in REFERENCE.items()}
        for same_counts in (True, False):
            for same_model in (True, False):
                with self.subTest(same_counts=same_counts, same_model=same_model):
                    measured = audit.copy()
                    if not same_counts:
                        measured.pop('phresh/ensemble/native')
                    matches, count_text, model_text, verdict = replay_evidence(measured, 'a', 'a' if same_model else 'b')
                    self.assertEqual(all(matches.values()), same_counts)
                    self.assertIn('18 of 18' if same_counts else '17 of 18', count_text)
                    self.assertIn('byte-identical' if same_model else 'different SHA-256', model_text)
                    self.assertEqual('only partially' in verdict, not (same_counts and same_model))

    def test_full_reports_surface_replay_failures(self):
        # Use the tracked full-run evidence even when testing the reduced smoke output.
        source = ROOT/'research'
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            for pattern in ['results/*.csv','results/baseline_metrics.json','reproducibility/manifest.json',
                            'reproducibility/phase1_details.json','artifacts/*.json','interpretability/disagreement.csv',
                            'interpretability/sample_overlap.csv','protocol_sensitivity/sensitivity.csv',
                            'protocol_sensitivity/scheme_probe.json']:
                for src in source.glob(pattern):
                    dest = out/src.relative_to(source)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dest)
            path = out/'results/baseline_metrics.json'
            audit = read_json(path)
            audit['phresh/ensemble/native']['tp'] += 1
            path.write_text(json.dumps(audit))
            path = out/'artifacts/D-42.json'
            candidate = read_json(path)
            candidate['sha256'] = '0'*64
            path.write_text(json.dumps(candidate))
            report(out)
            main = (out/'REPORT_PHASE_2.md').read_text()
            audit_report = (out/'REPRODUCIBILITY.md').read_text()
            self.assertIn('only partially supported', main)
            for section in ['1. Abstract', '5. Reproducibility audit', '14. Conclusions']:
                body = main.split('## '+section+'\n', 1)[1].split('\n## ', 1)[0]
                self.assertIn('17 of 18', body)
                self.assertIn('different SHA-256', body)
                self.assertNotIn('byte-identical', body)
            self.assertIn('17 of 18', audit_report)
            self.assertIn('different SHA-256', audit_report)
