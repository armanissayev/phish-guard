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
