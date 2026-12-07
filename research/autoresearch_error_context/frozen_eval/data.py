"""Hash-verified file iteration, weighted by complete trajectory. No model selection on outer panels."""
from collections import Counter
import torch
from registry import ROOT,CACHE,read,sha

def batches(role):
    if role not in ('fit','validation') and not (ROOT/'candidate_lock.json').exists():
        raise ValueError('locked panel')
    recs=read(ROOT/'frozen_eval'/('data_'+role+'.json'))
    counts=Counter((row['domain'],row['file']) for r in recs for row in r['rows'])
    for r in recs:
        z=torch.load(CACHE/role/r['object'],map_location='cpu')
        assert z['rows']==r['rows']
        w=torch.tensor([1/counts[row['domain'],row['file']] for row in z['rows']],device='cuda')
        yield z,w

def verify_objects(roles):
    for role in roles:
        for r in read(ROOT/'frozen_eval'/('data_'+role+'.json')):
            if sha(CACHE/role/r['object'])!=r['sha256']:
                raise ValueError('registered data changed: '+role+'/'+r['object'])
