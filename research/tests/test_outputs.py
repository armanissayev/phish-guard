"""Integration checks over the committed evidence and any fitted local artifacts."""
import os
import json
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import ROOT, digest, fingerprint, read_json, separated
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
        for r in results.values():
            measured = [r[k] for k in ('tp','fp','tn','fn')]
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
