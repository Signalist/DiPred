from pathlib import Path
import argparse
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from common import load,UNIT
from fit_state import device,probability
from scales import energies,BANDS

ROOT=Path(__file__).resolve().parent
class Local(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.layers=nn.Sequential(nn.Conv2d(15,24,3,padding=1,padding_mode='replicate'),nn.SiLU(),nn.Conv2d(24,2,1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self,z):
        n=len(z)
        hist,ref,cor=z[:,2:].reshape(n,3,2,20,32,64).unbind(1)
        lag=hist[:,:,[19,18,15,11]].flatten(1,2).unsqueeze(2).expand(-1,-1,20,-1,-1)
        diff=ref-torch.cat([hist[:,:,-1:],ref[:,:,:-1]],2)
        lead=torch.linspace(0,1,20,device=z.device)[None,None,:,None,None].expand(n,1,-1,32,64)
        x=torch.cat((lag,ref,cor,diff,lead),1).transpose(1,2).reshape(-1,15,32,64)
        h=self.layers(x)
        if self.kind=='difference':
            h=h-F.avg_pool2d(F.pad(h,(1,1,1,1),mode='replicate'),3,stride=1)
        return UNIT*h.reshape(n,20,2,32,64).transpose(1,2)

def run(seed):
    suffix="" if seed==42 else f"_{seed}"
    device()
    tr,va=load('fit'),load('source_selection')
    z,e=tr['z'].cuda(),tr['e'].cuda()
    x,y=va['z'].cuda(),va['e'].cuda()
    p=torch.tensor(probability(va['rows']),device='cuda',dtype=torch.float32)
    order=np.random.default_rng(seed).choice(len(z),(1500,8),p=probability(tr['rows']))
    logs=[]
    for kind in ['unrestricted','difference']:
        start=time.perf_counter()
        torch.manual_seed(seed)
        model=Local(kind).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.001)
        best=float('inf')
        for j in range(1501):
            row=dict(arm=kind,step=j,seed=seed,seconds=time.perf_counter()-start)
            if j%75==0:
                with torch.no_grad():
                    curve=p@((torch.cat([model(b) for b in x.split(8)])-y)**2).mean((1,3,4))
                    val=curve.mean().item()
                    row.update(val=val,early=curve[:5].mean().item(),late=curve[-5:].mean().item())
                    if val<best:
                        best=val
                        torch.save(dict(weights=model.state_dict(),step=j),ROOT/(kind+suffix+'.pt'))
            if j<1500:
                ids=order[j]
                pred=model(z[ids])
                loss=((pred-e[ids])/UNIT).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                row.update(loss=loss.item()*UNIT**2,grad=float(nn.utils.clip_grad_norm_(model.parameters(),2)))
                opt.step()
            logs.append(row)
    pd.DataFrame(logs).to_csv(ROOT/f'point_train{suffix}.csv.gz',index=False)
    rows=[]
    for role in ['source_selection','development','historical']:
        data=load(role)
        for kind in ['unrestricted','difference']:
            m=Local(kind).cuda()
            m.load_state_dict(torch.load(ROOT/(kind+suffix+'.pt'))['weights'])
            with torch.no_grad():
                for j in range(0,len(data['rows']),8):
                    ix=slice(j,j+8)
                    e=data['e'][ix].cuda()
                    d=m(data['z'][ix].cuda())
                    dyn=e-d-(e-d).mean(2,keepdim=True)
                    band=energies(e,d).cpu().numpy()
                    for r,series,delta in zip(data['rows'][ix],band,dyn.square().mean((1,3,4)).cpu().numpy()):
                        for t,v in enumerate(series):
                            for b,(base,power,dot) in zip(BANDS,v):
                                rows.append(dict(split=role,**r,arm=kind,lead=t+1,band=b,base=base,power=power,dot=dot,net=2*dot-power,full_centered_mse=delta[t]))
    pd.DataFrame(rows).to_csv(ROOT/f'point{suffix}.csv.gz',index=False)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed',type=int,default=42)
    run(ap.parse_args().seed)
