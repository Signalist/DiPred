"""Select independent measurement trajectories from identifiers, time and grid metadata."""
import json
import os
from pathlib import Path
import h5py
import numpy as np
import torch
from scipy.io import loadmat
from flow import RAW
from .io_data import ROOT, RESULTS, CACHE, DOMAINS, STARTS, role_ids, inventory, read_arrow, id_key
from .acquire import checksum,MD5

COHORTS=('naca',)+DOMAINS


def design():
    cohorts={}
    for domain in COHORTS:
        if domain=='shang':
            cohorts[domain]=[dict(file='Re413',re=413,starts=list(range(0,6301,900)),dt=.05,
                                   dims=[8000,135,80],source_md5=MD5)]
            continue
        role='development' if domain=='naca' else 'confirm'
        ids=role_ids(domain,role)
        meta={} if domain=='naca' else inventory(domain)
        rows=[]
        for name in ids:
            if domain=='naca':
                with h5py.File(RAW/name) as src:
                    t=src['t'][:]
                    info=dict(dims=[len(t),*src['u'].shape[1:]],dt=float(np.median(np.diff(t))))
                starts=[40]
            else:
                info=meta[name]
                starts=list(STARTS)
            assert max(starts)+820<=info['dims'][0]
            rows.append(dict(info,file=name,re=int(id_key(name)[0]),starts=starts))
        cohorts[domain]=rows
    return cohorts


def shang_grid():
    file=CACHE/'cylinder_vel.mat'
    assert checksum(file,'md5')==MD5
    grid=loadmat(str(file),variable_names=['x','y'])
    x,y=grid['x'].squeeze(),grid['y'].squeeze()
    assert x.shape==y.shape
    axis=int(np.argmax([abs(np.diff(x,axis=i)).mean() for i in (0,1)]))
    return axis, float(np.median(np.diff(x,axis=axis))),float(np.median(np.diff(y,axis=1-axis)))


def segments(domain,row):
    spans=[(s,820) for s in row['starts']]
    if domain=='naca':
        with h5py.File(RAW/row['file']) as src:
            for s,k in spans:
                yield np.stack([src[c][s:s+k,::2,::2] for c in ('u','v')]).astype('f4')
    elif domain=='shang':
        axis,dx,dy=shang_grid()
        assert dx!=0 and dy!=0
        file=CACHE/'cylinder_vel.mat'
        coords=loadmat(str(file),variable_names=['u','v'])
        for s,k in spans:
            planes=[]
            for key in ('u','v'):
                a=coords[key]
                assert sorted(a.shape[:2])==[80,135] and a.shape[2]==8000
                z=a[:,:,s:s+k].transpose(2,1-axis,axis)
                if dy<0: z=z[:,::-1]
                if dx<0: z=z[:,:,::-1]
                planes.append(z)
            v=torch.from_numpy(np.stack(planes).astype('f4'))
            yield torch.nn.functional.interpolate(v,(32,64),mode='area').numpy()
    else:
        yield from read_arrow(domain,row['file'],{row['file']:row},spans)


def cache_confirm(domain,seal):
    from .freeze import verify
    verify(seal)
    dest=CACHE/'confirm'/domain
    dest.mkdir(parents=True,exist_ok=True)
    evidence=[]
    for row in seal['cohorts'][domain]:
        for s,v in zip(row['starts'],segments(domain,row)):
            assert v.shape==(2,820,32,64) and np.isfinite(v).all(),(domain,row['file'],s)
            item=f"{Path(row['file']).stem}-{s}"
            # Physically separate prediction inputs and future references before invoking a model.
            paths=[]
            for label,array in [('x',v[:,:20]),('y',v[:,20:])]:
                path=dest/f'{item}-{label}.npy'
                tmp=dest/f'{item}-{label}.tmp.npy'
                np.save(tmp,array,allow_pickle=False)
                tmp.replace(path)
                paths.append(checksum(path,'sha256'))
            evidence.append(dict(file=row['file'],re=row['re'],start=s,dt=row['dt'],item=item,
                                 prefix_mean_square=float(np.mean(np.square(v[:,:20],dtype=np.float64))),
                                 prefix_sha256=paths[0],target_sha256=paths[1]))
    (RESULTS/f'sources_{domain}.json').write_text(json.dumps(evidence,indent=2)+'\n')
