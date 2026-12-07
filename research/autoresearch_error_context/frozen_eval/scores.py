"""All forecast scores use velocities in original units. Query and member axes are fixed."""
import numpy as np
import pandas as pd
import torch

QUERIES=('early_up_u','late_mid_u','late_down_u','early_up_v','late_up_minus_down_u','late_max_v')
def queries(z):
    early=z[...,0,:5,8:24,4:20].mean((-1,-2,-3))
    mid=z[...,0,-5:,8:24,24:40].mean((-1,-2,-3))
    down=z[...,0,-5:,8:24,44:60].mean((-1,-2,-3))
    ve=z[...,1,:5,8:24,4:20].mean((-1,-2,-3))
    up=z[...,0,-5:,8:24,4:20].mean((-1,-2,-3))
    peak=z[...,1,-5:,8:24,24:40].flatten(-3).amax(-1)
    return torch.stack((early,mid,down,ve,up-down,peak),-1)

def point(rows, arm, pred, y):
    err=(pred-y).double()
    mean=err.mean(2,keepdim=True)
    mse=err.square().mean((1,2,3,4))
    lead=err.square().mean((1,3,4))
    chan=err.square().mean((2,3,4))
    stat=mean.square().mean((1,2,3,4))
    dyn=(err-mean).square().mean((1,2,3,4))
    assert torch.allclose(mse,stat+dyn,rtol=1e-11,atol=1e-14)
    values=torch.cat([mse[:,None],stat[:,None],dyn[:,None],chan,lead],1).cpu().numpy()
    cols=['mse','mean_field','dynamic','u','v']+['L%02d'%i for i in range(1,21)]
    return [dict(r,arm=arm,**dict(zip(cols,a))) for r,a in zip(rows,values)]

def probability(rows, name, draws, y):
    assert draws.shape==(32,len(rows),len(QUERIES))
    target=queries(y).double()
    sort=draws.double().sort(0).values
    rank=torch.arange(1,33,device=y.device)[:,None,None]
    crps=(sort-target).abs().mean(0)-((2*rank-33)*sort).sum(0)/32**2
    lo,hi=torch.quantile(sort,sort.new_tensor([.05,.95]),dim=0)
    def pin(x,t):
        d=target-x
        return torch.maximum(t*d,(t-1)*d)
    a=torch.stack([crps,pin(lo,.05),pin(hi,.95),((target>=lo)&(target<=hi)),hi-lo,
                   target<lo,target>hi,sort.mean(0)-target],-1).cpu().numpy()
    fields=('crps','pb05','pb95','coverage','width','below','above','bias')
    return [dict(r,arm=name,query=q,**dict(zip(fields,v))) for r,mat in zip(rows,a) for q,v in zip(QUERIES,mat)]

def file_means(rows,metric):
    return rows.groupby(['domain','group','file','arm'],as_index=False)[metric].mean()
def primary(rows):
    f=file_means(pd.DataFrame(rows),'mse')
    return f.groupby('arm').mse.mean().to_dict()
def paired(a,b):
    a,b=np.asarray(a),np.asarray(b)
    idx=np.random.default_rng(42491).integers(len(a),size=(4000,len(a)))
    ci=100*(1-a[idx].mean(1)/b[idx].mean(1))
    return dict(n=len(a),absolute=a.mean(),reference=b.mean(),gain=100*(1-a.mean()/b.mean()),
        lo=np.quantile(ci,.025),hi=np.quantile(ci,.975),wins=int((a<b).sum()))
