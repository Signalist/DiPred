"""Fit only a zero-initialized residual above a frozen, strong conventional ensemble."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from score_panel import ROOT
from issue_matched import MatchedAffineIssue
from utility_scope.dynamics.train import batches,SOURCES,prob
from network import representation,joint,physical
from seven_bank import identity
from state_data import file_hash
from fit_state import device

class Increment(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.mlp=nn.Sequential(nn.Linear(142,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,8))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
    def forward(self,f):
        if self.mode=='power':
            f=f.clone();f[...,41:]=0
        pooled=f.mean((1,2,3),keepdim=True).expand_as(f)
        return .8*self.mlp(torch.cat((f,pooled),-1)).tanh()

@torch.inference_mode()
def prepare(role,mode,aff):
    mode='raw_action' if mode=='raw' else 'full'
    provenance={'source':identity(role),'mode':mode,'code':file_hash(Path(__file__)),
                'network':file_hash(ROOT/'dynamics/network.py'),'operator':file_hash(ROOT/'dynamics/local_law.py'),
                'affine':file_hash(ROOT/'controls/affine_matched_42_1200.pt')}
    key=hashlib.sha256(json.dumps(provenance,sort_keys=True).encode()).hexdigest()[:16]
    folder=Path('/tmp/dipred-fixed-center-v1');folder.mkdir(exist_ok=True)
    dst=folder/(role+'_'+key+'.pt')
    if dst.exists():return torch.load(dst)
    meta=[];parts=[]
    for x,b,y,rows in batches(role):
        x,b,y=(z.cuda() for z in (x,b,y))
        f,p,_=representation(x,b,mode);p=p[...,7:,:]
        residual=joint(y-aff.from_fields(x,b))
        err=residual.square().mean(-1)
        gram=p@p.transpose(-1,-2)/p.shape[-1]
        dot=(p*residual[...,None,:]).mean(-1)
        parts.append([z.cpu() for z in (f,gram,dot,err)])
        meta+=rows
    data={'meta':meta,'parts':[torch.cat(col) for col in zip(*parts)],'identity':provenance}
    tmp=dst.with_suffix('.partial');torch.save(data,tmp);tmp.replace(dst)
    return data

def risk(net,batch,idx):
    f,g,d,e=[z[idx].cuda() for z in batch['parts']]
    c=net(f)
    dp=(c*d).sum(-1);en=(c[...,None,:]@g@c[...,None])[...,0,0]
    return e-2*dp+en,dp,en,e

def evaluate(net,valid):
    rows=[]
    with torch.inference_mode():
        for role,b in valid.items():
            for i in range(0,len(b['meta']),8):
                sl=slice(i,i+8);loss,dot,en,base=risk(net,b,sl)
                vals=torch.stack([v.flatten(1).mean(1) for v in (loss,loss[:,:1],loss[:,:5],loss[:,-5:],base,dot,en)],1).tolist()
                for r,vs in zip(b['meta'][sl],vals):
                    rows.append(dict(**r,role=role,**dict(zip(('mse','first','early','late','base','dot','energy'),vs))))
    out=pd.DataFrame(rows)
    table=out.groupby(['role','domain','file'])[['mse','base']].mean().groupby(['role','domain']).mean()
    return float(np.log((table.mse/table.base).groupby('role').mean()).mean()),out

def fit(mode,seed,steps,aff):
    ds={r:prepare(r,mode,aff) for r in SOURCES}
    tr=SOURCES[:2];valid={r:ds[r] for r in SOURCES[2:]}
    scale={};p={}
    for r in tr:
        df=pd.DataFrame(ds[r]['meta'])
        df['e']=ds[r]['parts'][-1].flatten(1).mean(1).numpy()
        units=df.groupby(['domain','file']).e.mean().groupby('domain').mean()
        scale[r]=torch.tensor(df.domain.map(units).to_numpy(),device='cuda')
        p[r]=prob(ds[r]['meta'])
    torch.manual_seed(seed);rng=np.random.default_rng(seed);net=Increment(mode).cuda()
    tag=f'{mode}_{seed}_{steps}'
    opt=torch.optim.AdamW(net.parameters(),lr=.0015)
    best=np.inf;logs=[]
    for step in range(steps+1):
        rec={'step':step}
        if step%150==0 or step==steps:
            criterion,df=evaluate(net,valid)
            rec['criterion']=criterion
            if step==0:assert np.array_equal(df.mse.to_numpy(),df.base.to_numpy())
            if criterion<best:
                best=criterion
                torch.save({'weights':net.state_dict(),'mode':mode,'seed':seed,'step':step,'budget':steps},HERE/(tag+'.pt'))
                df.to_csv(HERE/(tag+'_windows.csv'),index=False)
        if step<steps:
            pieces=[];stats=[]
            for r in tr:
                ii=rng.choice(len(p[r]),6,p=p[r])
                er,dot,en,base=risk(net,ds[r],ii)
                pieces.append((er.flatten(1).mean(1)/scale[r][ii]).mean())
                stats.append(torch.stack([z.mean() for z in (er,er[:,:5],er[:,-5:],dot,en)]))
            loss=torch.stack(pieces).mean()
            opt.zero_grad();loss.backward()
            rec.update(zip(('loss','early','late','dot','energy'),torch.stack(stats).mean(0).tolist()))
            rec['grad_hidden']=float(net.mlp[0].weight.grad.norm())
            if step==1:assert rec['grad_hidden']>0
            rec['grad']=float(nn.utils.clip_grad_norm_(net.parameters(),3))
            opt.param_groups[0]['lr']=.0015 if step<steps*2/3 else .0004
            opt.step()
        logs.append(rec)
    pd.DataFrame(logs).to_csv(HERE/(tag+'_curve.csv'),index=False)
    print(tag,best,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--modes',nargs='+',default=['signed','power','raw'])
    p.add_argument('--seeds',type=int,nargs='+',default=[42]);p.add_argument('--steps',type=int,default=1200)
    a=p.parse_args();device();aff=MatchedAffineIssue(1200)
    for m in a.modes:
        for s in a.seeds:fit(m,s,a.steps,aff)
