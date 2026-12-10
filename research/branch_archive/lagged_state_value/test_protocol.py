import unittest

import torch
from experiment import init,smoke,folds,ROOT
from fit_state import load_split,normalize
from infer import Forecaster
from prefix_model import check

class RealProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base,cls.stats=init()
        cls.data=load_split('fit')
    def test_labels_indices_zero_and_fit(self):
        smoke(self.data,self.base,self.stats)
    def test_prefix_before_encoder(self):
        check(normalize({'f':self.data['f'][:2]},self.stats))
    def test_oracle_not_public(self):
        with self.assertRaises(ValueError):
            Forecaster('cross',0,42,'true_previous',None)
    def test_grouping(self):
        import json
        held=folds(self.data['rows'])
        self.assertEqual(sum(map(len,held)),31)
        self.assertEqual(len(set.union(*held)),31)
        for i,group in enumerate(held):
            usage=json.loads((ROOT/f'fold{i}/usage.json').read_text())
            self.assertEqual(group,set(usage['readout_train']))
            self.assertFalse(group.intersection(usage['state_train']))
if __name__=='__main__':
    unittest.main()
