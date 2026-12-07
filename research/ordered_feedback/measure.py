import os
import time
from collections import defaultdict
import h5py
import numpy as np
import pandas as pd
import torch
from .register import HERE, RESULT, CACHE, RAW, read, sha
from research.long_residual_innovation.score import residual_parts, save_gzip

def dataset(role):
    if role=="cylinder7":
        from .external import dataset as external
        return external()
    cases = read(HERE/'source-lock.json')['cases'][role]
    values = []
    for r in cases:
        i=r['start']
        directory=CACHE/'windows'
        directory.mkdir(parents=True,exist_ok=True)
        path=directory/(r['window_sha']+'.npy')
        if path.exists():
            uv=np.load(path,allow_pickle=False)
        else:
            with h5py.File(RAW/r['file']) as f:
                uv=np.stack([f[k][i:i+200][:,::2,::2] for k in ('u','v')]).astype('f')
            tmp=path.with_suffix(f'.{os.getpid()}.npy')
            np.save(tmp,uv)
            os.replace(tmp,path)
        assert sha(uv.tobytes()) == r['window_sha']
        values.append(torch.from_numpy(uv))
    return torch.stack(values), cases

def write_scores(p, base, data, rows, name, elapsed):
    # Channels, leads and boundary increments use the physical ordering of the publication.
    y = data[:,:,20:].unflatten(2,(9,20)).transpose(1,2).double()
    p,base = p.double(),base.double()
    err = y-p
    lead = err.square().mean((-1,-2))
    mean = err.mean(3,keepdim=True)
    dt = err.transpose(1,2).flatten(2,3)
    dt = torch.diff(dt,dim=2,prepend=torch.zeros_like(dt[:,:,:1]))
    dt = dt.unflatten(2,(9,20)).transpose(1,2).square().mean((-1,-2))
    pk = p.abs().amax((3,4,5))
    fail = (~pk.isfinite()) | (pk > 100*data[:,:,:20].abs().amax((1,2,3,4))[:,None,None])
    blocks = dict(mse=lead.mean(3),mean=mean.square().mean((3,4,5)),dynamic=(err-mean).square().mean((3,4,5)),
                  increment=dt.mean(3),boundary_increment=dt[:,:,:,0],peak=pk,failed=fail)
    blocks.update(residual_parts(p,base,y))
    n=len(rows)
    def table(index, cols):
        f=pd.DataFrame({k:v.numpy().reshape(-1) for k,v in cols.items()},index=index).reset_index()
        return f.join(pd.DataFrame(rows)[['file','start','group','re','aoa']],on='case').drop(columns='case')
    ix = pd.MultiIndex.from_product([range(n),range(1,10),['u','v']],names=['case','block','channel'])
    bx = table(ix,blocks)
    ix = pd.MultiIndex.from_product([range(n),range(1,10),['u','v'],range(1,21)],names=['case','block','channel','lead'])
    fx=table(ix,dict(mse=lead))
    fx['frame']=(fx.block-1)*20+fx.lead
    return fx,bx

def save_tables(bucket, folder, name):
    folder.mkdir(parents=True,exist_ok=True)
    for k,frames in bucket.items():
        frame=pd.concat(frames,ignore_index=True)
        save_gzip(frame,folder/(name+'-'+k+'.csv.gz'),'%.10g')

def replay(provider, method, protocol, data, rows, head=None, batch=5):
    bucket = defaultdict(list)
    t=time.monotonic()
    for i in range(0,len(data),batch):
        uv=data[i:i+batch]; x=uv[:,:,:20].cuda().contiguous()
        backend=provider.batch(i,len(uv)) if hasattr(provider,"batch") else provider
        stream=start(backend,method,protocol,x,head)
        ps,bs=[],[]
        for j in range(9):
            out=stream.issue()
            ps.append(out.cpu());bs.append(stream.last_base.cpu())
            if protocol=='B':stream.reveal(uv[:,:,20*(j+1):20*(j+2)].cuda())
        fx,bx=write_scores(torch.stack(ps,1),torch.stack(bs,1),uv,rows[i:i+len(uv)],method,0)
        bucket['frames'].append(fx);bucket['blocks'].append(bx)
    return bucket,time.monotonic()-t

def start(provider,method,protocol,x,head=None):
    from .stream import Stream
    return Stream(provider,method,protocol,x,head)
