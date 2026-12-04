import hashlib
import h5py
import numpy as np
import pandas as pd
import torch
from research.simpleres_regression.data import RAW
from .core import *

def inventory(role):
    if role=='short_extra':
        with h5py.File(RAW/'24150_20.h5') as f:
            return [dict(file='24150_20.h5',start=0,re=float(f['re'][()]),aoa=float(f['aoa'][()]),group='24150',frames=len(f['t']))]
    key={'locked12':'assessment','historical22':'confirmation'}.get(role,role)
    meta=json.loads((LONG/f'sources-{key}.json').read_text())['cases']
    if role=='fit':meta=[r for i,r in enumerate(meta) if i%8 in (1,6)]
    return meta

def measured(role,horizon):
    meta=inventory(role)
    keep=[r for r in meta if r['start']+20+horizon<=r['frames']]
    if not keep:return None,None,[]
    xs=[];record=[]
    for name,rr in pd.DataFrame(keep).groupby('file',sort=False):
        with h5py.File(RAW/name) as f:
            values=np.stack([f[k][:,::2,::2] for k in ('u','v')]).astype('f')
            dt=np.diff(f['t'][:].reshape(-1))
        assert np.allclose(dt,.02,atol=3e-6,rtol=0)
        for row in rr.to_dict('records'):
            x=values[:,row['start']:row['start']+20+horizon]
            if 'sha256' in row and horizon>=200:
                assert hashlib.sha256(x[:,:220].tobytes()).hexdigest()==row['sha256']
            assert np.isfinite(x).all()
            xs.append(torch.from_numpy(np.ascontiguousarray(x)))
            record.append(dict(row,physical_sha256=hashlib.sha256(x.tobytes()).hexdigest(),horizon=horizon))
    z=torch.stack(xs)
    y=z[:,:,20:].unflatten(2,(horizon//20,20)).transpose(1,2).contiguous()
    return z[:,:,:20].contiguous(),y,record
