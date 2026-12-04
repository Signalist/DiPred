"""Frozen evaluation on the two historically calibrated Reynolds-number groups."""
import hashlib
import json
import h5py
import numpy as np
import torch
from fit_state import restored,WEIGHTS,device
from flow import RAW
from state_data import acquire,Native,UNIT,unpack
from modes import observations
from source_model import ROOT
from evaluate_source import process,coefficients

@torch.inference_mode()
def main():
    device()
    native=Native()
    direct,simple=restored('direct_long',42),restored('simple_fit',42)
    stats=torch.load(WEIGHTS/'normalization.pt',map_location='cuda')
    receipt=[]
    for group in ('5025','19050'):
        fields={k:[] for k in ('native','simple','direct','truth','pixel_features')}
        rows=[]
        for path in sorted(RAW.glob(group+'_*.h5')):
            with h5py.File(path) as f:
                starts=np.linspace(0,len(f['u'])-40,4,dtype=int)
                raw=np.stack([np.stack([f[c][i:i+40,::2,::2] for c in ('u','v')]) for i in starts]).astype('float32')
                assert np.isfinite(raw).all()
                reynolds=float(np.asarray(f['re']).ravel()[0])
            receipt.append(dict(file=path.name,origins=starts.tolist(),sha256=hashlib.sha256(raw.tobytes()).hexdigest()))
            x,y=torch.tensor(raw,device='cuda').split(20,dim=2)
            b,signals,_,calls=acquire(native,x.contiguous())
            assert calls==16
            feat=(signals-stats['mean'])/stats['scale']
            vals=[b,b+UNIT*unpack(simple(feat)[0]),b+UNIT*unpack(direct(feat)[0]),y,
                  observations(x,b,signals,None,native.std)]
            for key,value in zip(fields,vals):
                fields[key].append(value.cpu())
            rows.extend(dict(file=path.name,origin=int(i),re=reynolds) for i in starts)
        assert len(rows)==20
        d={k:torch.cat(v) for k,v in fields.items()}
        d['rows']=rows
        for arm in ('oracle','published','point','local'):
            for seed in ([42] if arm=='oracle' else [42,7,109]):
                process(d,'cal'+group,arm,seed,{},coefficients(),coefficients(target='after_source'))
    (ROOT/'calibration_inputs.json').write_text(json.dumps(receipt,indent=2)+'\n')
if __name__=='__main__':
    main()
