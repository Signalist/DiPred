"""Read hash-checked measured cases. Calibration labels are used only for evaluation."""
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np
import torch
from prepare import CACHE
from modes import ROOT as PARENT, observations
from source_model import ROOT as PREVIOUS
from flow import RAW
from state_data import Native,acquire,unpack,UNIT,file_hash
from fit_state import restored,WEIGHTS

def records(role):
    if not role.startswith('cal'):
        path=CACHE/(role+'.pt')
        assert file_hash(path)==json.loads((PARENT/'verification.json').read_text())['intermediate_cache'][role]
        return torch.load(path)
    native=Native()
    direct,simple=(restored(a,42) for a in ('direct_long','simple_fit'))
    stats=torch.load(WEIGHTS/'normalization.pt',map_location='cuda')
    result={k:[] for k in ['native','direct','simple','truth','pixel_features']}
    rows=[]
    for item in json.loads((PREVIOUS/'calibration_inputs.json').read_text()):
        if not item['file'].startswith(role[3:]+'_'):
            continue
        with h5py.File(RAW/item['file']) as f:
            data=np.stack([np.stack([f[c][o:o+40,::2,::2] for c in ('u','v')]) for o in item['origins']]).astype('float32')
            re=float(np.asarray(f['re']).ravel()[0])
        assert hashlib.sha256(data.tobytes()).hexdigest()==item['sha256']
        x,y=torch.tensor(data,device='cuda').split(20,2)
        b,raw,_,calls=acquire(native,x.contiguous())
        assert calls==4*len(x)
        z=(raw-stats['mean'])/stats['scale']
        for key,value in zip(result,[b,b+UNIT*unpack(direct(z)[0]),b+UNIT*unpack(simple(z)[0]),y,observations(x,b,raw,None,native.std)]):
            result[key].append(value.cpu())
        rows.extend(dict(file=item['file'],origin=o,re=re) for o in item['origins'])
    assert len(rows)==20
    return dict(rows=rows,**{k:torch.cat(v) for k,v in result.items()})
