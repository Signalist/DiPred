"""Causal window-conditioned spatial projectors with one direct residual readout."""
from time import perf_counter
import torch

from research.corrector_residual_feedback.data import write_tensor
from .common import (OUT, ROOT, atomic_json, cohort_ids, development, groups, register,
                     save_csv, sha, study, subset)
from .features import series
from .training import metrics

METHODS=('WindowModes','ModesNoHistory','ModesPooled')
EDGES=(0,1,4,12,60)


def coordinates(x,p,h,arm):
    fields=[p-x[:,:,-1:], x-x[:,:,-1:]]
    if arm!='ModesNoHistory':
        fields.insert(0,h)
    z=torch.cat([series(v) for v in fields],dim=1)
    gram=z@z.mT
    try:
        values,u=torch.linalg.eigh(gram)
    except RuntimeError as error:
        if 'cusolver' not in str(error).lower():
            raise
        values,u=torch.linalg.eigh(gram.cpu())
        values,u=values.to(z.device),u.to(z.device)
    u=u.flip(-1)
    return z,u,values.flip(-1).clamp_min(0)


def slices(n,arm):
    if arm=='ModesPooled':
        return [slice(0,n)]
    return [slice(a,min(b,n)) for a,b in zip(EDGES,EDGES[1:])]


def normal_equations(data,ids,arm):
    tracks=groups([data.cases[i] for i in ids])
    n=40 if arm=='ModesNoHistory' else 60
    bands=slices(n,arm)
    a=torch.zeros((len(bands),n,n),device=data.x.device,dtype=torch.double)
    b=torch.zeros((len(bands),n,20),device=a.device,dtype=a.dtype)
    energy=torch.zeros(len(bands)+1,device=a.device,dtype=a.dtype)
    for ix in torch.tensor(ids).split(16):
        x,p=data.x[ix],data.p[ix]
        z,u,d=coordinates(x,p,x-data.previous_p[ix],arm)
        target=series(data.y[ix]-p)
        zy=z@target.mT
        w=torch.tensor([1/len(tracks[data.cases[i]['file']]) for i in ix],device=a.device,dtype=a.dtype)
        energy[-1]+=(target.square().sum((1,2))*w).sum()
        for k,sl in enumerate(bands):
            v=u[:,:,sl]
            q=v.mT@zy
            a[k]+=((v*(d[:,sl]*w[:,None])[:,None,:])@v.mT).sum(0)
            b[k]+=((v@q)*w[:,None,None]).sum(0)
            safe=d[:,sl]>d[:,:1]*1e-11
            energy[k]+=(q.square().sum(-1)*safe/d[:,sl].clamp_min(1e-18)*w[:,None]).sum()
    return a,b,(energy[:-1]/energy[-1]).tolist()


def fit(data,arm):
    a,b,oracle=normal_equations(data,list(range(len(data.cases))),arm)
    diag=a.diagonal(dim1=1,dim2=2)
    penalty=.001*torch.diag_embed(diag.clamp_min(1e-7*diag.mean(1,keepdim=True)))
    solution=torch.linalg.solve(a+penalty,b)
    assert ((a+penalty)@solution-b).abs().amax()/b.abs().amax()<1e-9
    return solution.float(),oracle


def forward(x,p,h,arm,weights):
    z,u,_=coordinates(x,p,h,arm)
    out=0.
    for a,sl in zip(weights,slices(z.shape[1],arm)):
        v=u[:,:,sl]
        out=out+(a.to(z).T@v)@(v.mT@z)
    return out.reshape(len(x),20,2,*x.shape[-2:]).transpose(1,2).float()


def forecast(data,arm,weights,h=None):
    h=data.x-data.previous_p if h is None else h
    return torch.cat([forward(x,p,q,arm,weights) for x,p,q in zip(data.x.split(12),data.p.split(12),h.split(12))])


def fit_scope(data,scope,arms):
    start=perf_counter()
    rows={}
    for arm in arms:
        weights,oracle=fit(data,arm)
        path=OUT/'checkpoints'/f'{scope}_{arm}.pt'
        write_tensor(path,weights.cpu())
        rows[arm]=dict(path=str(path.relative_to(ROOT)),sha256=sha(path),step=0,solver='closed_form_ridge',
                       real_parameters=weights.numel(),training_tracks=sorted(groups(data.cases)),
                       windows=len(data.cases),oracle_training_fractions=oracle)
    atomic_json(OUT/f'modes_{scope}.json',dict(models=rows,seconds=perf_counter()-start))
    return rows


def screen():
    assert not (OUT/'FROZEN.json').exists()
    register()
    subj=study()
    train=subj.get('train')[0]
    _,ext=development(subj)
    dev=subset(ext,cohort_ids(ext.cases))
    begin=perf_counter()
    rows=[]
    for arm in METHODS:
        weights,oracle=fit(train,arm)
        summary,tracks=metrics(dev,forecast(dev,arm,weights))
        rows.append(dict(arm=arm,**summary,tracks=tracks,oracle=oracle))
        print('SCREEN',arm,summary,oracle,flush=True)
    atomic_json(OUT/'modes_screening.json',dict(rows=rows,seconds=perf_counter()-begin))


if __name__=='__main__':
    screen()
