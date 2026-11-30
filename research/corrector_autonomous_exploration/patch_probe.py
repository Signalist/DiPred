"""Rapid mechanism probe using the window modes independently on 8x8 tiles."""
from time import perf_counter
from types import SimpleNamespace

import torch
from research.corrector_residual_feedback.data import write_tensor
from . import modes
from .common import OUT, ROOT, atomic_json, cohort_ids, development, groups, sha, study, subset
from .training import metrics


def tiles(x):
    n,c,t,y,xsize=x.shape
    return x.reshape(n,c,t,4,8,8,8).permute(0,3,5,1,2,4,6).reshape(-1,c,t,8,8)


def untile(v):
    return v.reshape(-1,4,8,2,20,8,8).permute(0,3,4,1,5,2,6).reshape(-1,2,20,32,64)


def coordinates(x,p,h):
    z=torch.cat([modes.series(v) for v in (h,p-x[:,:,-1:],x-x[:,:,-1:])],1)
    # Rank-deficient patches can fail the batched cuSOLVER eigensolver. The
    # symmetric CPU LAPACK decomposition computes the same Gram projectors.
    gram=(z@z.mT).cpu()
    d,u=torch.linalg.eigh(gram)
    return z,u.flip(-1).to(x.device),d.flip(-1).clamp_min(0).to(x.device)


def tile_fit(data,ids):
    n=60
    dev=data.p.device
    a=torch.zeros(4,n,n,dtype=torch.double,device=dev)
    b=torch.zeros(4,n,20,dtype=torch.double,device=dev)
    energy=torch.zeros(5,dtype=torch.double,device=dev)
    membership=groups([data.cases[i] for i in ids])
    for ix in torch.tensor(ids).split(4):
        p,x,h,y=map(tiles,(data.p[ix],data.x[ix],data.x[ix]-data.previous_p[ix],data.y[ix]-data.p[ix]))
        z,u,d=coordinates(x,p,h)
        r=modes.series(y)
        w=torch.tensor([1/len(membership[data.cases[i]['file']]) for i in ix],device=dev,dtype=torch.double).repeat_interleave(32)
        zy=z@r.mT
        energy[-1]+=(r.square().sum((1,2))*w).sum()
        for k,sl in enumerate(modes.slices(n,'WindowModes')):
            v=u[:,:,sl]
            q=v.mT@zy
            a[k]+=((v*(d[:,sl]*w[:,None])[:,None,:])@v.mT).sum(0)
            b[k]+=((v@q)*w[:,None,None]).sum(0)
            energy[k]+=(q.square().sum(-1)*(d[:,sl]>d[:,:1]*1e-11)/d[:,sl].clamp_min(1e-18)*w[:,None]).sum()
    diag=a.diagonal(dim1=1,dim2=2)
    weights=torch.linalg.solve(a+.001*torch.diag_embed(diag.clamp_min(1e-7*diag.mean(1,keepdim=True))),b)
    return weights.float(),(energy[:-1]/energy[-1]).tolist()


def output(data,w):
    values=[]
    for ix in torch.arange(len(data.cases)).split(4):
        x,p,h=map(tiles,(data.x[ix],data.p[ix],data.x[ix]-data.previous_p[ix]))
        z,u,_=coordinates(x,p,h)
        r=0.
        for a,sl in zip(w,modes.slices(60,'WindowModes')):
            v=u[:,:,sl]
            r=r+(a.to(z).T@v)@(v.mT@z)
        values.append(untile(r.reshape(-1,20,2,8,8).transpose(1,2).float()))
    return torch.cat(values)


def run():
    assert not (OUT/'FROZEN.json').exists()
    s=study()
    data=s.get('train')[0]
    _,ext=development(s)
    dev=subset(ext,cohort_ids(ext.cases))
    tracks=sorted(groups(data.cases))
    ids=[i for i,c in enumerate(data.cases) if tracks.index(c['file'])%4!=0]
    fold=subset(data,sorted(set(range(len(data.cases)))-set(ids)))
    start=perf_counter()
    w,ceiling=tile_fit(data,ids)
    rows=[]
    for label,d in [('train_fold0',fold),('quick_dev72',dev)]:
        v=output(d,w)
        summary,by_track=metrics(d,v)
        rows.append(dict(split=label,**summary,tracks=by_track))
        print('PATCH',label,summary,flush=True)
    p=OUT/'checkpoints'/'PatchModes_fold0.pt'
    write_tensor(p,w.cpu())
    atomic_json(OUT/'patch_screening.json',dict(rows=rows,seconds=perf_counter()-start,weights=sha(p),
                training_tracks=sorted({data.cases[i]['file'] for i in ids}),oracle=ceiling,windows=len(ids),
                status='diagnostic only, training subset; no full fitting or historical selection'))


if __name__=='__main__':
    run()
