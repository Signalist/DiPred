"""Replace only the learned-history span by an equal-rank low-frequency control in the projection study."""
import argparse,json,math,os,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from bank_twelve import AugmentedLibrary
from combine_data import ROOT,device,file_hash
from dense_combine import loader,weights
from projected_issue import Projected,blocks,field,representations
from project_train import risk,evaluate

CACHE=Path(os.getenv('DIPRED_COMBINATION_DENSE_CACHE','/tmp/dipred-combination-dense-v5'))

def basis_split(arr,q,s):
    observed=[arr[:,:,8]-s,arr[:,:,9]-s,*[z-s for z in arr[:,:,:6].unbind(2)]]
    d=torch.stack([blocks(v) for v in observed],-2).double()
    norm=d/d.square().mean(-1,keepdim=True).clamp_min(1e-18).sqrt()
    cov=norm@norm.transpose(-2,-1)/norm.shape[-1]
    eig=torch.linalg.eigvalsh(cov);rank=(eig>eig[...,-1:]*1e-6).sum(-1)
    coord=torch.arange(8,device=q.device,dtype=torch.float64)+.5
    b=[]
    for my,mx in ((0,0),(0,1),(1,0),(1,1)):
        mode=torch.cos(math.pi*my*coord/8)[:,None]*torch.cos(math.pi*mx*coord/8)[None]
        mode=mode/mode.norm()
        for ch in range(2):
            row=q.new_zeros(2,8,8,dtype=torch.float64);row[ch]=mode;b.append(row.flatten())
    matrix=torch.stack(b)
    qd=blocks(q-s);coef=qd.double()@matrix.T
    mask=torch.arange(8,device=q.device)<rank[...,None]
    par=((coef*mask)@matrix).float()
    return qd,par,qd-par,rank

def inputs(x,arr,arm='signed'):
    h,e,q,s=(arr[:,:,k] for k in (8,9,10,11))
    qd,p,n,r=basis_split(arr,q,s)
    f,u,scale=representations(x,h,e,s,None,qd,p,n,arm)
    return f,u,scale,r

@torch.inference_mode()
def pack(role):
    h=file_hash(ROOT/'smooth_refuter.py')[:12]+file_hash(ROOT.parent/'projected_issue.py')[:12]
    if role.startswith('sim'):h+=file_hash(ROOT.parent/f'{role}_lineage.json')[:12]
    path=CACHE/f'smooth_{role}_{h}.pt'
    if path.exists():
        d=torch.load(path,map_location='cpu');return d['data'],d['rows']
    lib=AugmentedLibrary();acc=[];rows=[];rank=[]
    for raw,ids in loader(role):
        x,b,v,y=(raw[k].cuda() for k in ('x','b','v','y'));arr,_,_=lib(x,b,v)
        f,u,scale,r=inputs(x,arr)
        h,e,q,s=(arr[:,:,k] for k in (8,9,10,11));err=blocks(y-s)
        stats=[f,scale,(u@u.transpose(-1,-2))/u.shape[-1],(u*err[...,None,:]).mean(-1),err.square().mean(-1),
               torch.stack([(y-z).square().flatten(1).mean(1) for z in (s,h,e,q)],1)]
        acc.append([z.cpu() for z in stats]);rows.extend(ids);rank.extend(r.float().mean((1,2,3)).tolist())
    data=[torch.cat(z) for z in zip(*acc)];tmp=path.with_suffix('.part');torch.save(dict(data=data,rows=rows,rank=rank),tmp);tmp.replace(path)
    pd.DataFrame(rows).assign(mean_rank=rank).to_csv(ROOT/f'smooth_{role}_rank.csv.gz',index=False)
    return data,rows

def train(tag,seed):
    device();tr=['fit']+(['sim_fit'] if tag=='multi' else []);va=['source_selection']+(['sim_validation'] if tag=='multi' else [])
    parts={r:pack(r) for r in [*tr,*va]};val={r:parts[r] for r in va};steps=1500
    rng=np.random.default_rng(seed);torch.manual_seed(seed);net=Projected('signed').cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001);best=np.inf;rows=[];t0=time.perf_counter()
    dest=ROOT/f'smooth_{tag}_{seed}'
    for j in range(steps+1):
        entry={'update':j}
        if j%150==0 or j==steps:
            criterion,metrics,frame=evaluate(net,val);entry.update(criterion=criterion,**metrics)
            if criterion<best:
                best=criterion;torch.save(dict(weights=net.state_dict(),step=j,seed=seed,track=tag,scores=metrics),dest.with_suffix('.pt'))
                frame.to_csv(str(dest)+'_source.csv.gz',index=False)
        if j<steps:
            cells=[]
            for role in tr:
                data,ids=parts[role];idx=rng.choice(len(ids),12//len(tr),p=weights(ids));cells.append(risk(net,data,idx))
            er,dot,en=[torch.cat(v) for v in zip(*cells)]
            loss=er.mean()/.02**2;opt.zero_grad(set_to_none=True);loss.backward();g=nn.utils.clip_grad_norm_(net.parameters(),3.)
            opt.param_groups[0]['lr']=.001 if j<steps*2/3 else .0003;opt.step()
            entry.update(mse=float(er.mean()),grad=float(g),dot=float(dot.mean()),energy=float(en.mean()))
        rows.append(entry)
    pd.DataFrame(rows).to_csv(dest.with_suffix('.csv'),index=False)
    print(tag,seed,best,time.perf_counter()-t0,flush=True)

class SmoothIssue:
    def __init__(self,tag='multi',seed=42):
        self.lib=AugmentedLibrary();self.net=Projected('signed').cuda().eval()
        self.net.load_state_dict(torch.load(ROOT/f'smooth_{tag}_{seed}.pt',map_location='cuda')['weights'])
    @torch.inference_mode()
    def __call__(self,x,b,v):
        arr,_,_=self.lib(x,b,v);f,u,scale,_=inputs(x,arr)
        return arr[:,:,11]+field((self.net(f,scale)[...,None]*u).sum(-2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag',choices=['matched','multi']);p.add_argument('--seed',type=int,default=42);a=p.parse_args();train(a.tag,a.seed)
