"""Family-partitioned cache keeps destination labels out of rotating training/selection."""
import json
import hashlib
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from issued import HERE as UPSTREAM,bundle,stream
from history import experts
from fit_state import device

HERE=Path(__file__).resolve().parent
CACHE=Path(os.environ.get('DIPRED_RISK_CACHE','/tmp/dipred-risk-balance-v1'))
TRAIN=('fit','sim_fit','train')
VAL=('source_selection','sim_validation','valid')
FAMILIES=('source','numerical_cylinder','numerical_controlled_cylinder','numerical_foil','numerical_fsi','shear_flow','rayleigh_benard')
HOLDS=('shear_flow','rayleigh_benard','numerical_fsi')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def prepare():
    device();CACHE.mkdir(exist_ok=True,parents=True)
    receipts={}
    for role in TRAIN+VAL:
        released=bundle(role);data=released['data']
        cuts={};i=0
        for inp,rows in stream(role):
            n=len(rows);sl=slice(i,i+n)
            assert rows==released['rows'][sl] and torch.equal(inp['x'],data[0][sl]) and torch.equal(inp['y'],data[2][sl])
            x=inp['x'].cuda()
            with torch.no_grad():
                h=experts(x).cpu()
            for family in sorted(set(r['domain'] for r in rows)):
                sel=[j for j,r in enumerate(rows) if r['domain']==family]
                assert family in FAMILIES
                box=cuts.setdefault(family,dict(rows=[],pieces=[]))
                box['rows'].extend([rows[j] for j in sel])
                box['pieces'].append([v[sel].contiguous() for v in (inp['x'],inp['b'],inp['v'],h,data[1][sl],inp['y'])])
            i+=len(rows)
        assert i==len(data[0])
        subset='fit' if role in TRAIN else 'val'
        for family,box in cuts.items():
            pack=dict(rows=box['rows'],arrays=dict(zip(('x','b','v','h','lib','y'),
                [torch.cat(v) for v in zip(*box['pieces'])])))
            name=f'{subset}_{family}.pt'
            tmp=CACHE/(name+'.part');torch.save(pack,tmp);os.replace(tmp,CACHE/name)
            receipts[name]=dict(role=role,family=family,files=len({r['file'] for r in pack['rows']}),
               windows=len(pack['rows']),sha256=sha(CACHE/name),upstream_manifest=sha(UPSTREAM/(role+'_identity.json')))
        print(role,i,flush=True)
    (HERE/'source_cache.json').write_text(json.dumps(receipts,indent=2)+'\n')


def load(family,role):
    assert family in FAMILIES and role in ('fit','val')
    return torch.load(CACHE/f'{role}_{family}.pt',map_location='cpu')


def probs(rows):
    f=pd.Series([r['file'] for r in rows])
    rate=1./f.map(f.value_counts())
    return (rate/rate.sum()).to_numpy()


if __name__=='__main__':
    prepare()
