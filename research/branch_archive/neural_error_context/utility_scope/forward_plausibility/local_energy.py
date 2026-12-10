"""Train the unchanged scalar critic to rank target-facing local perturbations of the issued center."""
import json
import time
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from plaus_data import HERE,SOURCE,TRAIN,device,data,sample,sha
from plaus_net import PathNet,deltas,matched_power,stats
from action import tile,lift,rms


class LocalEnergy(PathNet):
    def __init__(self):
        super().__init__('local')

    def map_value(self,ctx,m,s,x,p):
        z=torch.cat((ctx,((p-m)/s).asinh(),(deltas(p,x,1)/s).asinh(),(deltas(p,x,4)/s).asinh()),1)
        return self.read(self.encode(z))


def fit():
    device();ds=data()['direction'];seed=42;steps=600
    torch.manual_seed(seed);rng=np.random.default_rng(seed);dx=np.random.default_rng(741)
    idx={r:rng.choice(len(d['rows']),(steps,2),p=d['prob']) for r,d in ds.items()}
    m=LocalEnergy().cuda();opt=torch.optim.AdamW(m.parameters(),lr=.001);start=time.perf_counter();logs=[]
    for step in range(steps):
        x,b,c,y,scale,wrong=sample(ds,step,idx);n=len(x);ctx,mean,sd=m.context(x,b)
        j=torch.as_tensor(dx.integers(0,7,n),device='cuda');raw=b[torch.arange(n,device='cuda'),:,j]-c
        bank=torch.stack((y-c,raw,deltas(c,x,1),wrong-c),1)
        chosen=torch.as_tensor(dx.integers(0,4,n),device='cuda')
        u=bank[torch.arange(n,device='cuda'),chosen]
        u=u*lift(rms(sd.expand_as(c)).clamp_min(1e-7)/rms(u).clamp_min(1e-7))
        flips=torch.as_tensor(dx.choice([-1.,1.],size=n),device='cuda',dtype=x.dtype)[:,None,None,None,None]
        u=u*flips
        paths=[c+.12*u,c-.12*u,y,matched_power(y,c)]
        rep=lambda v:torch.cat([v]*4)
        maps=m.map_value(rep(ctx),rep(mean),rep(sd),rep(x),torch.cat(paths))
        plus,minus,yes,no=maps.chunk(4)
        signed=tile(u*(y-c)).sign()
        margin=4*(tile(plus)-tile(minus))*signed
        gap=(yes-no).flatten(1).mean(1)
        loc=F.softplus(-margin).mean();adj=F.softplus(-gap).mean();loss=.85*loc+.15*adj
        opt.zero_grad(set_to_none=True);loss.backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),3)
        opt.param_groups[0]['lr']=.001 if step<400 else .00025;opt.step()
        logs.append(dict(step=step+1,objective=loss.item(),local_loss=loc.item(),power_loss=adj.item(),
               local_accuracy=(margin>0).float().mean().item(),power_accuracy=(gap>0).float().mean().item(),grad=float(gn),seconds=time.perf_counter()-start))
        if (step+1)%150==0:print(step+1,round(np.mean([z['local_accuracy'] for z in logs[-150:]]),4),flush=True)
    tag='local_42_600'
    pd.DataFrame(logs).to_csv(HERE/(tag+'_train.csv'),index=False)
    torch.save(dict(mode='local',steps=steps,seed=seed,weights=m.state_dict()),HERE/(tag+'.pt'))
    r=dict(tag=tag,head_sha=sha(HERE/(tag+'.pt')),source_split_sha=sha(HERE/'source_split.json'),center_sha=sha(SOURCE/'expanded_affine_42_1200.pt'),
           code_sha=sha(HERE/'local_energy.py'),inference_code_sha=sha(HERE/'plaus_net.py'),
           samples=3600,steps=steps,params=sum(p.numel() for p in m.parameters()),wall_seconds=time.perf_counter()-start)
    (HERE/(tag+'_receipt.json')).write_text(json.dumps(r,indent=2)+'\n')


if __name__=='__main__':fit()
