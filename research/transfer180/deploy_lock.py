"""Verify the exact implementations and model selection consumed by the sealed predictors."""
from .common import HERE, digest, load, save

FILES=('protocol/deploy.json','protocol/freeze.json','protocol/compact-lock.json',
       'protocol/nested-lock.json','protocol/separate-lock.json','registry.py','online.py',
       'baseline.py','unroll.py','separate.py','predict.py','outer.py','score.py','deploy_lock.py')

def record():
    save(HERE/'protocol/deployment-sources.json',{k:digest(HERE/k) for k in FILES})

def verify():
    source=load(HERE/'protocol/deployment-sources.json')
    if set(source)!=set(FILES):raise ValueError('Deployment source inventory differs')
    for name,expected in source.items():
        if digest(HERE/name)!=expected:raise ValueError('Deployment source differs: '+name)

