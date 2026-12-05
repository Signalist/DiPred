"""Train a nonlinear native increment with a fixed, exactly recoverable history forecast."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
REV=HERE.parent/'reverse_observer'
sys.path.insert(0,str(REV))
import argparse
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from ordinary import Direct,makeunits
from issued import bundle
from fit_reverse import rates
from fit_state import device
from state_data import file_hash
import fit_spatial as src
from spatial_cycle import SpatialRepair,hist_fields

class NullHead(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.direct=Direct()
    def forward(self,x,z,h):
        null=hist_fields(z)
        if self.arm=='history':
            return h+(self.direct(x,null)-null[:,:,0])
        if self.arm=='nested':
            # A common batch shape avoids artificial differences between the equal-input legs.
            xx=torch.cat((x,x))
            zz=torch.cat((z,null))
            forecast=self.direct(xx,zz)
            a,b=forecast.chunk(2)
            return h+(a-b)
        return h+(self.direct(x,z)-z[:,:,0])

def make(role,pack):
    x,z,y=pack['data']
    imgs,center=src.data(role,'history',pack)
    net=SpatialRepair('history').cuda().eval()
    net.load_state_dict(torch.load(REV/'spatial_history_42_1200.pt',map_location='cpu')['weights'])
    preds=[]
    with torch.no_grad():
        for i in range(0,len(x),6):
            sl=slice(i,i+6)
            preds.append(net(x[sl].cuda(),z[sl].cuda(),imgs[sl].cuda(),center[sl].cuda()).cpu())
    return x,z,y,torch.cat(preds)

@torch.no_grad()
def evaluate(net,data,meta):
    records=[]
    for role in src.VAL:
        for i in range(0,len(meta[role]),6):
            sl=slice(i,i+6);x,z,y,h=[q[sl].cuda() for q in data[role]]
            p=net(x,z,h);err=(p-y).square();base=(h-y).square()
            delta=p-h;physical=(p-y)-(p-y).mean(2,True)
            vals=[v.flatten(1).mean(1) for v in (err,base,(z[:,:,0]-y).square(),err[:,:,:1],err[:,:,:5],err[:,:,-5:],physical.square(),delta.square(),delta*(y-h))]
            for rec,vs in zip(meta[role][sl],torch.stack(vals,1).tolist()):
                records.append(dict(rec,role=role,**dict(zip(('mse','history_base','ff6','first','first5','last5','dynamic','energy','dot'),vs))))
    d=pd.DataFrame(records);q=d.groupby(['role','domain','file'])[['mse','ff6']].mean().groupby(['role','domain']).mean()
    return float(np.log((q.mse/q.ff6).groupby('role').mean()).mean()),d

def run(arms,seeds):
    device();raw={r:bundle(r) for r in src.TRAIN+src.VAL}
    d={r:make(r,v) for r,v in raw.items()}
    meta={r:v['rows'] for r,v in raw.items()}
    weights={r:rates(meta[r]) for r in src.TRAIN}
    units={r:torch.tensor(pd.DataFrame(meta[r]).domain.map(makeunits(raw[r])).to_numpy(),device='cuda') for r in src.TRAIN}
    for arm in arms:
        for seed in seeds:
            torch.manual_seed(seed);rng=np.random.default_rng(seed)
            net=NullHead(arm).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0008)
            tag=f'{arm}_{seed}_1200';best=np.inf;logs=[]
            for k in range(1201):
                rec=dict(step=k)
                if k%150==0:
                    value,scores=evaluate(net,d,meta);rec['criterion']=value
                    if k==0:assert np.array_equal(scores.mse.to_numpy(),scores.history_base.to_numpy())
                    if value<best:
                        best=value;scores.to_csv(HERE/(tag+'_windows.csv.gz'),index=False)
                        torch.save(dict(arm=arm,seed=seed,selected=k,weights=net.state_dict()),HERE/(tag+'.pt'))
                if k<1200:
                    losses=[];parts=[]
                    for r in src.TRAIN:
                        idx=rng.choice(len(weights[r]),4,p=weights[r]);x,z,y,h=[v[idx].cuda() for v in d[r]]
                        p=net(x,z,h);err=(p-y).square();losses.append((err.flatten(1).mean(1)/units[r][idx]).mean())
                        parts.append(torch.stack([v.mean() for v in (err,err[:,:,:1],err[:,:,:5],err[:,:,-5:],(p-h).square(),(p-h)*(y-h))]))
                    loss=torch.stack(losses).mean();opt.zero_grad();loss.backward()
                    rec['hidden_grad']=float(net.direct.context[0].weight.grad.norm())
                    if k==1:assert rec['hidden_grad']>0
                    rec['grad']=float(nn.utils.clip_grad_norm_(net.parameters(),3));rec['objective']=float(loss)
                    rec.update(zip(('mse','first','first5','last5','energy','dot'),torch.stack(parts).mean(0).tolist()))
                    opt.param_groups[0]['lr']=.0008 if k<800 else .0002;opt.step()
                logs.append(rec)
            x,z,_,h=[q[:4].cuda() for q in d['source_selection']]
            with torch.no_grad():null_diff=float((net(x,hist_fields(z),h)-h).abs().max())
            if arm=='nested':assert null_diff<1e-7
            pd.DataFrame(logs).to_csv(HERE/(tag+'_curve.csv'),index=False)
            (HERE/(tag+'_identity.json')).write_text(json.dumps(dict(null_max=null_diff,seed=seed,budget=1200,parameters=sum(p.numel() for p in net.parameters()),files={r:file_hash(REV/(r+'_identity.json')) for r in d},base=file_hash(REV/'spatial_history_42_1200.pt'),weights=file_hash(HERE/(tag+'.pt'))),indent=2)+'\n')
            print(tag,best,null_diff,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arms',nargs='+',default=['nested','plain','history'])
    p.add_argument('--seeds',nargs='+',type=int,default=[42])
    a=p.parse_args();run(a.arms,a.seeds)
