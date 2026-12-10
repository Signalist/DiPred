"""Fit and verify a short-step defect operator on past observations only."""
import csv
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from fit_state import device,probability
from ref_train import dataset
from ref_model import ROOT,UNIT

class LocalLaw(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(6,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,2,1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,a,b,c):
        inp=torch.cat((c/.1,(c-b)/UNIT,(b-a)/UNIT),1).contiguous(memory_format=torch.channels_last)
        return 2*c-b+UNIT*self.net(inp).float()

def law_load():
    p=torch.load(ROOT/'ref_local_law.pt',map_location='cpu')
    m=LocalLaw();m.load_state_dict(p['weights'])
    return m.eval().requires_grad_(False)

def main():
    device();torch.manual_seed(42)
    tr,va=dataset('fit'),dataset('source_selection')
    x=tr['x'];v=va['x']
    p=torch.tensor(probability(va['rows']),device='cuda',dtype=torch.float32)
    rng=np.random.default_rng(9731)
    ids=rng.choice(len(x),(1600,32),p=probability(tr['rows']))
    steps=rng.integers(3,20,size=(1600,32))
    m=LocalLaw().cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(m.parameters(),lr=.001)
    best=float('inf');rows=[]
    for j in range(1601):
        row=dict(update=j)
        if j%100==0:
            with torch.no_grad():
                et=[];ep=[];elin=[]
                for batch in v.split(4):
                    states=[batch[:,:,k:k+17].transpose(1,2).flatten(0,1) for k in range(4)]
                    case=[m(*states[:3]),states[2],2*states[2]-states[1]]
                    for arr,pred in zip((et,ep,elin),case):
                        arr.append((pred-states[-1]).square().reshape(len(batch),-1).mean(1))
                row.update(val=float(p@torch.cat(et)),persist=float(p@torch.cat(ep)),linear=float(p@torch.cat(elin)))
                if row['val']<best:
                    best=row['val'];torch.save(dict(weights=m.state_dict(),step=j,val=best),ROOT/'ref_local_law.pt')
        if j<1600:
            idx,t=ids[j],steps[j]
            states=[x[idx,:,t-3+k] for k in range(4)]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                error=((m(*states[:3])-states[-1])/UNIT).square().mean()
            opt.zero_grad(set_to_none=True);error.backward()
            row.update(train=float(error)*UNIT**2,grad=float(nn.utils.clip_grad_norm_(m.parameters(),2)));opt.step()
        rows.append(row)
    import pandas as pd
    pd.DataFrame(rows).to_csv(ROOT/'ref_law_training.csv.gz',index=False)
    print('fit measured 3->1',best,rows[-1],flush=True)
if __name__=='__main__':main()
