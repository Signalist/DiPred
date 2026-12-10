"""Common issued fields; target values are exposed only by the training and scoring loaders."""
import json
import os
from pathlib import Path
import torch
from common import legal
from fit_state import device,load_split,restored,WEIGHTS
from state_data import file_hash,OUT,UNIT,unpack
from law import Law
from mean.mean_model import restore
from external_data import CACHE as OLD_CACHE, ROOT as V4

ROOT=Path(__file__).resolve().parent
LOCAL=Path(os.environ.get('DIPRED_V5_CACHE','/tmp/dipred-neural-error-v5'))
OLD_PHASES=('confirm','reserve','foil','settings','paired')

def pathset(role):
    if role in OLD_PHASES:
        m=json.loads((V4/f'{role}_cache.json').read_text())['records']
        return [(OLD_CACHE/role/r['cache'],r,role) for r in m]
    m=json.loads((ROOT/f'{role}_cache.json').read_text())['records']
    return [(LOCAL/role/r['cache'],r,role) for r in m]

class Reference:
    def __init__(self):
        self.scale=Law('separable')
        self.biv=restore('biv',42,2250)
    def __call__(self,x,b,v):
        z=legal(x,b,v);return v+self.biv.location(z,self.scale.scale(z))

@torch.no_grad()
def source(role):
    device();data=load_split(role)
    direct=restored('direct_long',42)
    stats=torch.load(WEIGHTS/'normalization.pt',map_location='cuda')
    predictions=[]
    for f,b in zip(data['f'].split(10),data['b'].split(10)):
        a=(f.cuda()-stats['mean'])/stats['scale']
        predictions.append((b.cuda()+UNIT*unpack(direct(a)[0])).cpu())
    return dict(x=data['x'],b=data['b'],y=data['y'],rows=data['rows'],v=torch.cat(predictions))

def iterdata(role):
    if role in ('fit','source_selection','historical','development'):
        raw=source(role)
        for i in range(0,len(raw['x']),8):
            rows=[dict(file=a['file'],origin=a['origin'],group=str(a['re']),domain='source',modality='real',rate=1) for a in raw['rows'][i:i+8]]
            yield ({k:raw[k][i:i+8] for k in ('x','b','y','v')},rows)
        return
    exclude=set()
    if role in ('sim_fit','sim_validation'):
        ledger=json.loads((ROOT/f'{role}_lineage.json').read_text())
        exclude={(rec['domain'],rec['file']) for rec in ledger['files'] if not rec['unique']}
    for path,r,ph in pathset(role):
        if (r['domain'],r['file']) in exclude:continue
        assert file_hash(path)==r['sha256']
        raw=torch.load(path,map_location='cpu')
        rows=[dict(file=r['file'],origin=o,group=r['group'],domain=r['domain'],modality=r['domain'].split('_')[0] if ph=='paired' or role not in OLD_PHASES else 'real',rate=r.get('rate',1)) for o in r['origins']]
        yield raw,rows
