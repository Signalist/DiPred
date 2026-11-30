"""Training-only error attribution and issue-time template diagnostics."""
import numpy as np
import h5py
import torch
from .data import OUT,RAW,atomic_json,subject,write


def run():
    s=subject()
    data=s.get('train')[0]
    rows=[]
    for start in range(0,len(data.cases),12):
        ix=slice(start,start+12)
        x,p,y,h=data.x[ix],data.p[ix],data.y[ix],data.x[ix]-data.previous_p[ix]
        mean=x.mean(2,keepdim=True)
        var=x.var(2,keepdim=True)
        yzero=y.abs().sum(1,keepdim=True)==0
        always=(x.abs().sum(1,keepdim=True)==0).all(2,keepdim=True)
        ever=(x.abs().sum(1,keepdim=True)==0).any(2,keepdim=True)
        reference=p-y
        terms=dict(native=reference.square(),hold=(x[:,:,-1:]-y).square(),mean=(mean-y).square(),
                   native_at_observed_zero=reference.square()*always,native_at_ever_zero=reference.square()*ever,
                   native_at_future_zero=reference.square()*yzero,observed_zero_fraction=always.double(),
                   future_zero_fraction=yzero.double(),dynamic_variance=var,
                   history_last=h[:,:,-1:].square(),target_var_about20=(y-y.mean(2,keepdim=True)).square(),
                   target_mean_error=(p.mean(2,keepdim=True)-y.mean(2,keepdim=True)).square(),
                   target_temporal_error=(reference-reference.mean(2,keepdim=True)).square())
        vals={k:a.double().flatten(1).mean(1).tolist() for k,a in terms.items()}
        for j,case in enumerate(data.cases[ix]):
            rows.append(dict(file=case['file'],re=case['re'],start=case['start'],**{k:v[j] for k,v in vals.items()}))
    write('training_diagnostics',rows)
    geo=[]
    for f in sorted({c['file'] for c in data.cases}):
        with h5py.File(RAW/f,'r') as h:
            x,y,t=(np.array(h[k]) for k in ('x','y','t'))
            geo.append(dict(file=f,dt=float(np.median(np.diff(t))),dx=float(np.median(np.diff(x[::2,::2],axis=1))),
                            dy=float(np.median(np.diff(y[::2,::2],axis=0))),nx=64,ny=32,
                            x_mixed=float(abs(np.diff(x,axis=0)).max()),y_mixed=float(abs(np.diff(y,axis=1)).max()),
                            has_units='units' in h['u'].attrs))
    write('training_geometry',geo)
    print({k:np.mean([r[k] for r in rows]) for k in vals},flush=True)

if __name__=='__main__':
    run()
