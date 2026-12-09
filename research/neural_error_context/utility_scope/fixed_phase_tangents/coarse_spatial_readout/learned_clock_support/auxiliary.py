"""Learn a causal short forecast on true observed physical suffixes."""

import numpy as np
import pandas as pd
import torch
from torch import nn

from clock_support import CUTS, common_history, moments
from fit_phase import save


STEPS=128


class ShortForecast(nn.Module):
    def __init__(self,width=12):
        super().__init__()
        self.spatial=nn.Sequential(nn.Conv2d(10,width,3,padding=1),nn.SiLU(),
                                   nn.Conv2d(width,width,3,padding=1),nn.SiLU(),
                                   nn.Conv2d(width,8,3,padding=1))
        nn.init.zeros_(self.spatial[-1].weight)
        nn.init.zeros_(self.spatial[-1].bias)

    def forward(self,x):
        s=x.square().mean((1,2,3,4),keepdim=True).sqrt().clamp_min(1e-4)
        cur=x[:,:,-1:]
        z=((x-cur)/s).flatten(1,2)
        return cur+self.spatial(z).reshape(len(x),2,4,*x.shape[-2:])*s


def support_inputs(x,rate):
    z=common_history(x,rate)
    feature=torch.stack(tuple(z[:,:,cut-5:cut] for cut in CUTS),dim=1)
    value=torch.stack(tuple(z[:,:,cut:cut+4] for cut in CUTS),dim=1)
    return feature,value


def draw(table,ids):
    a=table.iloc[ids]
    sets=[[w.index.to_numpy() for _,w in a[a.pool.eq(p)].groupby("file")] for p in ("current","old")]
    assert all(sets)
    rng=np.random.default_rng(42)
    return [np.asarray([rng.choice(v[rng.integers(len(v))]) for v in sets for _ in range(2)]) for _ in range(STEPS)]


def fit(x,y,table,ids,folder):
    torch.manual_seed(42)
    net=ShortForecast().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.002)
    normal=float((y[ids]-x[ids,:,:,-1:]).square().mean().clamp_min(1e-10))
    loss=[]
    for step,choice in enumerate(draw(table,ids),1):
        a,b=x[choice].flatten(0,1),y[choice].flatten(0,1)
        opt.zero_grad(set_to_none=True)
        prediction=net(a)
        error=(prediction-b).square().mean()
        (error/normal).backward()
        grad=torch.stack([p.grad.square().sum() for p in net.parameters()]).sum().sqrt()
        assert torch.isfinite(grad)
        if step==1:
            torch.testing.assert_close(prediction,a[:,:,-1:].expand_as(prediction),atol=0,rtol=0)
        if step==2:
            assert net.spatial[0].weight.grad.abs().sum()>0
        opt.step()
        loss.append((step,float(error.detach()),float(grad.detach())))
    folder.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(loss,columns=["update","short_physical_mse","gradient"]).to_csv(folder/"train.csv",index=False)
    torch.save(net.state_dict(),folder/"weights.pt")
    groups=sorted(map(int,table.group.iloc[ids].unique()))
    save(folder,groups=groups,windows=len(ids),loss_scale=normal,updates=STEPS,seed=42,
         source_only_observed_targets=True,new_native_denoises=0,new_confirmation_opened=0)
    return net


@torch.no_grad()
def apply(net,x):
    return torch.cat([net(z.flatten(0,1)).unflatten(0,(len(z),len(CUTS))) for z in x.split(12)])


@torch.no_grad()
def forecast_ff(helper,x):
    return torch.cat([helper.ff(f.flatten(0,1))[:,:,:4].unflatten(0,(len(f),len(CUTS))) for f in x.split(12)])


def signed(y,point):
    error=y-point
    return torch.cat(tuple(moments(error[:,j]) for j in range(error.shape[1])),dim=1)
