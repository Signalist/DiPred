"""Train same-size coefficient networks against exact local physical MSE moments."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from basis_data import HERE,TRAIN,VALID,ARMS,inputs,device
from fit_reverse import rates
from state_data import file_hash

class Coefficients(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(20,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,2))
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)
    def forward(self,available):
        return self.body(available).tanh()

def mse(net,f,g,inner,b):
    # The normalized candidate coefficients see only f. The physical target is attached below.
    a=net(f)
    dot=(a*inner).sum(-1)
    energy=torch.einsum('...j,...jk,...k->...',a,g,a)
    return b+energy-2*dot,energy,dot

def group(data):
    return rates(data['meta'])

def unit(d):
    t=pd.DataFrame(d['meta'])
    t['ff']=d['ff'].numpy()
    a=t.groupby(['domain','file']).ff.mean().groupby('domain').mean()
    return torch.as_tensor(t.domain.map(a).to_numpy(),device='cuda')

def base_scale(d,arm,roles):
    f=torch.cat([d[r]['basis'][arm][0].flatten(0,-2) for r in roles],0)
    return f.mean(0).cuda(),f.std(0,unbiased=False).clamp_min(1e-4).cuda()

@torch.no_grad()
def validate(net,d,arm,mu,std):
    rows=[]
    for role in VALID:
        data=d[role]
        for first in range(0,len(data['meta']),48):
            idx=slice(first,first+48)
            f,g,a=[p[idx].cuda() for p in data['basis'][arm]]
            b=data['base'][idx].cuda()
            loss,energy,dot=mse(net,((f-mu)/std).clamp(-8,8),g,a,b)
            values=torch.stack([p.mean((1,2)) for p in (loss,b,energy,dot)]+
                               [loss[:,:,0].mean(1),loss[:,:,-1].mean(1),data['ff'][idx].cuda()],1)
            for row,cs in zip(data['meta'][idx],values.tolist()):
                rows.append(dict(row,role=role,**dict(zip(('mse','center','energy','alignment','early5','late5','fforma6'),cs))))
    tab=pd.DataFrame(rows)
    agg=tab.groupby(['role','domain','file'])[['mse','fforma6']].mean().groupby(level=[0,1]).mean()
    risk=float(np.log((agg.mse/agg.fforma6).groupby('role').mean()).mean())
    return risk,tab

def run(arms,seed,budget):
    device()
    data={r:inputs(r) for r in TRAIN+VALID}
    rep={r:group(data[r]) for r in TRAIN}
    units={r:unit(data[r]) for r in TRAIN}
    for arm in arms:
        t0=time.perf_counter()
        torch.manual_seed(seed)
        gen=np.random.default_rng(seed)
        net=Coefficients().cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.001)
        mu,std=base_scale(data,arm,TRAIN)
        tag=f'{arm}_{seed}_{budget}'
        cp=HERE/(tag+'.pt')
        logs=[];best=np.inf
        for step in range(budget+1):
            rec=dict(step=step)
            if step%150==0 or step==budget:
                score,t=validate(net,data,arm,mu,std)
                rec['criterion']=score
                if step==0:
                    assert np.array_equal(t.mse.to_numpy(),t.center.to_numpy())
                if score<best:
                    best=score
                    ck=dict(arm=arm,seed=seed,budget=budget,step=step,model=net.state_dict(),mu=mu.cpu(),std=std.cpu())
                    torch.save(ck,cp)
                    t.to_csv(HERE/(tag+'_windows.csv.gz'),index=False)
            if step<budget:
                risks=[];aux=[]
                for r in TRAIN:
                    idx=gen.choice(len(rep[r]),4,p=rep[r])
                    d=data[r]
                    f,g,a=[p[idx].cuda() for p in d['basis'][arm]]
                    b=d['base'][idx].cuda()
                    loss,energy,dot=mse(net,((f-mu)/std).clamp(-8,8),g,a,b)
                    risks.append((loss.mean((1,2))/units[r][idx]).mean())
                    aux.append(torch.stack([p.mean() for p in (loss,energy,dot,loss[:,:,0],loss[:,:,-1])]))
                obj=torch.stack(risks).mean()
                opt.zero_grad()
                obj.backward()
                mem=float(net.body[0].weight.grad.norm())
                if step==1:assert mem>0
                opt.param_groups[0]['lr']=.001 if step<budget*2/3 else .00025
                rec.update(objective=float(obj),hidden_grad=mem,grad=float(nn.utils.clip_grad_norm_(net.parameters(),3)))
                opt.step()
                rec.update(zip(('mse','energy','alignment','early5','late5'),torch.stack(aux).mean(0).tolist()))
            logs.append(rec)
            if step%150==0:
                print(tag,step,rec['criterion'],flush=True)
        pd.DataFrame(logs).to_csv(HERE/(tag+'_curve.csv'),index=False)
        identity=dict(arm=arm,budget=budget,seed=seed,params=sum(p.numel() for p in net.parameters()),criterion=best,
                      code=file_hash(Path(__file__)),file_hash=file_hash(cp),time=time.perf_counter()-t0,
                      source={r:file_hash(HERE/f'{r}_identity.json') for r in data})
        (HERE/(tag+'_checkpoint.json')).write_text(json.dumps(identity,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--budget',type=int,default=900)
    a=p.parse_args()
    run(a.arms,a.seed,a.budget)
