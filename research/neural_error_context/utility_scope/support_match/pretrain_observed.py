"""Test signed memory on a chronologically held part of the actually observed window."""
import argparse
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from evidence import HERE,CACHE,TRAIN,VALID,pack,normalize,device,HistoryReference
from fit_reverse import rates
from state_data import file_hash
from support_operator import MemoryRepair

ARMS=('shared','pool','unsigned','no_error')

class ObservedMemory(nn.Module):
    def __init__(self,arm):
        super().__init__()
        model=MemoryRepair(arm)
        self.embed=model.embed
        self.value=model.value
        self.arm=arm
        self.decode=nn.Sequential(nn.Conv2d(54,32,1),nn.SiLU(),nn.Conv2d(32,28,3,padding=1),nn.SiLU(),nn.Conv2d(28,2,1))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def forward(self,x,h,k,s,m,detail=False):
        # No path reads the final four true measurements.
        n=len(x)
        q=k[:,16:24]
        support_key=k[:,:16]
        if self.arm=='unsigned':
            values=m[:,:16]
        elif self.arm=='no_error':
            values=torch.zeros_like(s[:,:16])
        else:
            values=s[:,:16]
        retrieved,probs=MemoryRepair.retrieve(self,support_key,values,q,self.arm)
        fields=torch.cat((retrieved,q),2).reshape(n,2,4,24,8,16).transpose(1,2).reshape(n*4,48,8,16)
        fields=F.interpolate(fields,size=(32,64),mode='bilinear',align_corners=False)
        mean,scale=normalize(x)
        last=x[:,:,-1:]
        trend=(last-x[:,:,-5:-4])/scale
        physical=torch.cat((((h-last)/scale).asinh(),((last-mean)/scale).asinh().expand(-1,-1,4,-1,-1),
                            trend.asinh().expand(-1,-1,4,-1,-1)),1)
        physical=physical.transpose(1,2).reshape(n*4,6,32,64)
        update=self.decode(torch.cat((fields,physical),1)).reshape(n,4,2,32,64).transpose(1,2)*scale
        hat=h+update
        if detail:
            ent=-(probs*probs.clamp_min(1e-12).log()).sum(2).mean()
            return hat,ent
        return hat

def prepare(role):
    raw,meta=pack(role)
    x,z,y,k,sg,u,h=raw
    rec=HERE/f'{role}_support.json'
    identity={'support':file_hash(rec),'builder':file_hash(Path(__file__))}
    name=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:14]
    dst=CACHE/f'{role}_prior16_{name}.pt'
    if dst.exists():
        obj=torch.load(dst,map_location='cpu')
        assert obj['identity']==identity
        v=obj['value']
    else:
        engine=HistoryReference()
        with torch.no_grad():
            v=torch.cat([engine(x[j:j+12,:,:16].cuda().contiguous())[:,:,:4].cpu() for j in range(0,len(x),12)])
        tmp=dst.with_suffix('.part')
        torch.save({'identity':identity,'value':v},tmp)
        tmp.replace(dst)
    return (x[:,:,:16],v,k,sg,u,x[:,:,16:]),meta

def take(d,idx):
    *a,y=[t[idx].cuda() for t in d]
    return a,y

@torch.no_grad()
def score(net,data,obs):
    rows=[]
    for r in VALID:
        for j in range(0,len(obs[r]),8):
            a=slice(j,j+8)
            x,y=take(data[r],a)
            p=net(*x)
            vals=torch.stack([(t-y).square().flatten(1).mean(1) for t in (p,x[1])],1)
            for rec,v in zip(obs[r][a],vals.tolist()):
                rows.append(dict(rec,role=r,mse=v[0],base=v[1]))
    d=pd.DataFrame(rows)
    g=d.groupby(['role','domain','file'])[['mse','base']].mean().groupby(level=['role','domain']).mean()
    return float(np.log((g.mse/g.base).groupby('role').mean()).mean()),d

def run(arms,seed,budget):
    device()
    D={};M={}
    for r in TRAIN+VALID:
        D[r],M[r]=prepare(r)
    pri={r:rates(M[r]) for r in TRAIN}
    source={}
    for r in TRAIN:
        x,h,k,a,b,y=D[r]
        d=pd.DataFrame(M[r]);d['mse']=(h-y).square().flatten(1).mean(1).numpy()
        domain=d.groupby(['domain','file']).mse.mean().groupby('domain').mean()
        source[r]=torch.tensor(d.domain.map(domain).to_numpy(),device='cuda')
    for arm in arms:
        tag=f'pre_{arm}_{seed}_{budget}'
        torch.manual_seed(seed)
        gen=np.random.default_rng(seed)
        m=ObservedMemory(arm).cuda()
        opt=torch.optim.AdamW(m.parameters(),lr=.001)
        history=[];best=np.inf
        for j in range(budget+1):
            rec=dict(step=j)
            if j%100==0 or j==budget:
                c,s=score(m,D,M)
                if j==0:
                    assert np.array_equal(s.mse.to_numpy(),s.base.to_numpy())
                rec['criterion']=c
                if c<best:
                    best=c
                    torch.save(dict(arm=arm,seed=seed,steps=budget,step=j,model=m.state_dict()),HERE/f'{tag}.pt')
                    s.to_csv(HERE/f'{tag}_windows.csv.gz',index=False)
            if j<budget:
                loss=[];entropy=[]
                for r in TRAIN:
                    ix=gen.choice(len(pri[r]),4,p=pri[r])
                    x,y=take(D[r],ix)
                    p,e=m(*x,detail=True)
                    val=(p-y).square().flatten(1).mean(1)
                    loss.append((val/source[r][ix]).mean())
                    entropy.append(e)
                obj=torch.stack(loss).mean();opt.zero_grad();obj.backward()
                g=float(m.embed[0].weight.grad.norm())
                if j==1:
                    assert g>0
                rec.update(loss=float(obj),mem_grad=g,entropy=float(torch.stack(entropy).mean()),grad=float(nn.utils.clip_grad_norm_(m.parameters(),3)))
                opt.param_groups[0]['lr']=.001 if j<budget*2/3 else .00025
                opt.step()
            history.append(rec)
            if j%100==0 or j==budget:
                pd.DataFrame(history).to_csv(HERE/f'{tag}_curve.csv',index=False)
                print(tag,j,rec['criterion'],flush=True)
        receipt=dict(arm=arm,updates=budget,weights=file_hash(HERE/f'{tag}.pt'),criterion=best,
                     code=file_hash(Path(__file__)),network=file_hash(HERE/'support_operator.py'),
                     support={r:file_hash(HERE/f'{r}_support.json') for r in D})
        (HERE/f'{tag}_identity.json').write_text(json.dumps(receipt,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--steps',type=int,default=600)
    a=p.parse_args()
    run(a.arms,a.seed,a.steps)
