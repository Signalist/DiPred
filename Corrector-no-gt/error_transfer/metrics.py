"""Window and frame metrics, evaluated after release of each policy's own field."""
import fcntl
import os
import tempfile
import pandas as pd
from .data import ROOT


def record(out,domain,seed,role,arm,batch,t,v,y):
    d=v-y;e=d.square().mean((1,3,4));dc=d.mean(2).square().mean((1,2,3))
    av=v-v.mean(2,keepdim=True);ay=y-y.mean(2,keepdim=True)
    import torch
    mat=torch.cat([e]+[z[:,None] for z in (dc,ay.square().mean((1,2,3,4)),av.square().mean((1,2,3,4)),(av*ay).mean((1,2,3,4)))],1).cpu().numpy()
    for r,l in zip(batch,mat):
        out.append(dict(domain=domain,seed=seed,role=role,arm=arm,file=r['file'],condition=r['re'],origin=r['start'],t=t,
                        mse=l[:20].mean(),dc=l[20],truth_ac=l[21],pred_ac=l[22],cross_ac=l[23],**{f'e{j+1}':l[j] for j in range(20)}))


def save(rows,domain,role,H,seed):
    new = pd.DataFrame(rows)
    dest = ROOT/'results'/f'{domain}_{role}_{H}_{seed}.csv.gz'
    dest.parent.mkdir(exist_ok=True)
    # Serialize updates by arm. Each atomic replacement leaves a readable gzip on interruption.
    from .data import CACHE
    CACHE.mkdir(parents=True,exist_ok=True)
    with (CACHE/(dest.name+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if dest.exists():
            old = pd.read_csv(dest)
            new = pd.concat((old[~old.arm.isin(new.arm.unique())],new),ignore_index=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent,suffix='.csv.gz',delete=False) as tmp:
            name = tmp.name
        try:
            new.to_csv(name,index=False)
            os.replace(name,dest)
        finally:
            if os.path.exists(name):
                os.remove(name)
