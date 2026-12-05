"""Fully supervised spatial mixture and plain residual head on the exact same seven issued fields."""
import argparse,json,time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from issued import HERE,bundle
from fit_reverse import rates
from affine_stack import Affine
from fit_state import device
class Direct(nn.Module):
    def __init__(self):
        super().__init__()
        self.context=nn.Sequential(nn.Conv2d(44,20,3,padding=1),nn.SiLU(),nn.Conv2d(20,20,3,padding=1),nn.SiLU())
        self.head=nn.Sequential(nn.Conv2d(49,40,1),nn.SiLU(),nn.Conv2d(40,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,2,1))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
    def forward(self,x,b):
        n,c,j,t,h,w=b.shape;mean=x.mean(2,True);var=(x-mean).square().mean(2)
        scale=(F.avg_pool2d(var,7,1,3,count_include_pad=False)+.02*var.mean((-2,-1),True)+1e-12).sqrt().unsqueeze(2)
        norm=(b-mean.unsqueeze(2))/scale.unsqueeze(2);obs=(x-mean)/scale
        ctx=self.context(torch.cat((obs.asinh().flatten(1,2),(mean/scale).squeeze(2).asinh(),scale.squeeze(2).log().clamp(-18,10)),1))
        delta=norm-torch.cat((obs[:,:,-1:,None].expand(-1,-1,j,1,-1,-1),norm[:,:,:,:-1]),3)
        reshape=lambda z:z.permute(0,3,1,2,4,5).reshape(n*t,-1,h,w)
        lead=torch.linspace(0,1,t,device=x.device).view(1,t,1,1,1).expand(n,-1,-1,h,w)
        inp=torch.cat((ctx[:,None].expand(-1,t,-1,-1,-1).flatten(0,1),reshape(norm.asinh()),reshape(delta.asinh()),lead.flatten(0,1)),1)
        return b[:,:,0]+scale*self.head(inp).reshape(n,t,c,h,w).transpose(1,2)
class HistoryAffine(Affine):
    def forward(self,x,b):
        return super().forward(x,b[:,:,[0,1,2,3,3,2,1]])

def net(arm):
    if arm=='hist_affine':return HistoryAffine()
    return Affine() if arm=='affine' else Direct()
def makeunits(pack):
    x,b,y=pack['data'];tab=pd.DataFrame(pack['rows'])
    vals=[]
    for j in range(0,len(x),10):
        sl=slice(j,j+10);vals+=(b[sl,:,0]-y[sl]).square().flatten(1).mean(1).tolist()
    tab['mse']=vals;return tab.groupby(['domain','file']).mse.mean().groupby('domain').mean()
def input_batch(pack,idx):
    return [a[idx].cuda() for a in pack['data']]
@torch.inference_mode()
def audit(model,pack,roles):
    rec=[]
    for r in roles:
        ds=pack[r]
        for i in range(0,len(ds['rows']),6):
            sl=slice(i,i+6);x,b,y=input_batch(ds,sl);err=(model(x,b)-y).square();base=(b[:,:,0]-y).square()
            vals=torch.stack([v.flatten(1).mean(1) for v in (err,base,err[:,:,:4],err[:,:,-4:])],1).tolist()
            for m,v in zip(ds['rows'][sl],vals):rec.append(dict(**m,role=r,**dict(zip(('mse','base','early4','late4'),v))))
    d=pd.DataFrame(rec);t=d.groupby(['role','domain','file'])[['mse','base']].mean().groupby(['role','domain']).mean()
    return np.log((t.mse/t.base).groupby('role').mean()).mean(),d
def run(track,arms,steps,seed):
    device();tr=['fit','sim_fit'];va=['source_selection','sim_validation']
    if track=='expanded':tr+=['train'];va+=['valid']
    ds={r:bundle(r) for r in tr+va};probs={r:rates(ds[r]['rows']) for r in tr};units={}
    for r in tr:units[r]=torch.tensor(pd.DataFrame(ds[r]['rows']).domain.map(makeunits(ds[r])).to_numpy(),device='cuda')
    for arm in arms:
        rng=np.random.default_rng(seed);torch.manual_seed(seed);m=net(arm).cuda()
        if arm in ('affine','hist_affine'):nn.init.zeros_(m.logits[-1].weight);nn.init.zeros_(m.logits[-1].bias)
        opt=torch.optim.AdamW(m.parameters(),lr=.001);best=np.inf;logs=[];tag=f'{track}_{arm}_{seed}_{steps}'
        for step in range(steps+1):
            row=dict(step=step)
            if step%150==0 or step==steps:
                score,d=audit(m,ds,va);row['criterion']=score
                if score<best:
                    best=score;d.to_csv(HERE/(tag+'_windows.csv.gz'),index=False)
                    torch.save(dict(weights=m.state_dict(),selected=step,arm=arm,track=track,seed=seed,budget=steps),HERE/(tag+'.pt'))
            if step<steps:
                losses=[];en=[];ranges=[]
                for r in tr:
                    ix=rng.choice(len(probs[r]),12//len(tr),p=probs[r]);x,b,y=input_batch(ds[r],ix)
                    out=m(x,b);err=(out-y).square()
                    losses.append((err.flatten(1).mean(1)/units[r][ix]).mean())
                    en.append((out-b[:,:,0]).square().mean())
                    ranges.append(torch.stack([v.mean() for v in (err,err[:,:,:4],err[:,:,-4:])]))
                loss=torch.stack(losses).mean();opt.zero_grad();loss.backward()
                row.update(zip(('mse','early4','late4'),torch.stack(ranges).mean(0).tolist()))
                row.update(objective=float(loss),energy=float(torch.stack(en).mean()),grad=float(nn.utils.clip_grad_norm_(m.parameters(),3)))
                opt.param_groups[0]['lr']=.001 if step<steps*2/3 else .00025;opt.step()
            logs.append(row)
        pd.DataFrame(logs).to_csv(HERE/(tag+'_curve.csv'),index=False);print(tag,best,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('track');p.add_argument('--arms',nargs='+',default=['affine','direct']);p.add_argument('--steps',type=int,default=1200);p.add_argument('--seed',type=int,default=42);a=p.parse_args();run(a.track,a.arms,a.steps,a.seed)
