"""Read the registered PIV crop and decode physical units independently of study paths."""
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import adaptive_avg_pool2d


def source_record(path, meta):
    h=hashlib.md5()
    with Path(path).open('rb') as f:
        for buf in iter(lambda:f.read(4*1024**2),b''):h.update(buf)
    if h.hexdigest()!=meta['md5']:raise ValueError('publisher digest mismatch')
    with np.load(path,allow_pickle=False) as z:
        t=z['time'].ravel();x=z['x'].ravel();y=z['y'].ravel();sc=z['norm_values']
        v=z['velocities'];mask=z['mask']
    dt=np.diff(t);nom=float(np.median(dt))
    if v.shape!=(1000,len(y),len(x),2) or not (dt>0).all() or not np.array_equal(np.rint((t-t[0])/nom),np.arange(1000)):
        raise ValueError('bad dimensions or discontinuous series')
    ix=np.flatnonzero((x>=50)&(x<=400));ix=ix[np.argsort(x[ix])]
    iy=np.flatnonzero((y>=-100)&(y<=100));iy=iy[np.argsort(y[iy])]
    if len(ix)<64 or len(iy)<32:raise ValueError('physical field of view unavailable')
    snaps=[]
    for i in range(0,len(t),20):
        u=v[i:i+20][:,iy][:,:,ix]
        a=mask[i:i+20][:,iy][:,:,ix]
        value=(u*(sc[1]-sc[0])+sc[0]).astype('float32')
        ok=np.isfinite(value)&(np.isfinite(a)&(a!=0))[...,None]
        num=torch.from_numpy(np.where(ok,value,0)).permute(0,3,1,2)
        den=torch.from_numpy(ok.astype('float32')).permute(0,3,1,2)
        snaps.append(adaptive_avg_pool2d(num,(32,64))/adaptive_avg_pool2d(den,(32,64)))
    allframes=torch.cat(snaps).transpose(0,1).unsqueeze(0)
    obs=allframes[:,:,:20];m=obs.nanmean((-1,-2),keepdim=True)
    obs=torch.where(obs.isfinite(),obs,m)
    if not obs.isfinite().all():raise ValueError('missing prefix component')
    return obs,allframes[:,:,20:],dict(dt=nom,dt_min=float(dt.min()),dt_max=float(dt.max()),t0=float(t[0]),t_end=float(t[-1]))
