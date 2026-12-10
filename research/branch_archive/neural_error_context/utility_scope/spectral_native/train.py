"""Identical physical-only risk on matched source files and batch schedules."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
REV=HERE.parent/'reverse_observer'
sys.path.append(str(REV))
from issued import bundle
from fit_reverse import rates
from fit_state import device
from spatial_cycle import center_net
from ordinary import makeunits
from physical_metrics import rows as physical
from state_data import file_hash
from spectral_operator import SpectralResidual

TRAIN=('fit','sim_fit','train')
VALID=('source_selection','sim_validation','valid')

def prepare(roles):
    packs={r:bundle(r) for r in roles}
    base=center_net('history')
    result={}
    with torch.no_grad():
        for r,p in packs.items():
            x,z,y=p['data']
            h=torch.cat([base(x[i:i+12].cuda(),z[i:i+12].cuda()).cpu() for i in range(0,len(x),12)])
            result[r]=[x,z,y,h]
    return result,packs

def take(data,index):
    return [d[index].cuda() for d in data]

@torch.no_grad()
def validation(net,sets,rows,emit=False):
    records=[]
    for role in VALID:
        for first in range(0,len(rows[role]),6):
            sl=slice(first,first+6)
            x,z,y,h=take(sets[role],sl)
            p,f,d,q=net(x,z,h,True)
            e=(p-y).square()
            baseline=(h-y).square()
            truth=(z[:,:,0]-y).square()
            if emit:
                records+=physical([dict(r,role=role) for r in rows[role][sl]],net.arm,p,y,h)
                continue
            a=torch.stack([v.flatten(1).mean(1) for v in (e,baseline,truth,e[:,:,:1],e[:,:,:5],e[:,:,-5:],f.square(),d.square(),(d*(y-h)))],1)
            for r,values in zip(rows[role][sl],a.cpu().tolist()):
                records.append(dict(r,role=role,**dict(zip(('mse','history','ff6','first','early5','late5','free_energy','direction_energy','direction_align'),values))))
    t=pd.DataFrame(records)
    if emit:return t
    q=t.groupby(['role','domain','file'])[['mse','ff6']].mean().groupby(['role','domain']).mean()
    c=float(np.log((q.mse/q.ff6).groupby('role').mean()).mean())
    return c,t

def run(arms,seed,steps):
    device()
    data,packs=prepare(TRAIN+VALID)
    rows={r:p['rows'] for r,p in packs.items()}
    priors={r:rates(rows[r]) for r in TRAIN}
    units={r:torch.tensor(pd.DataFrame(rows[r]).domain.map(makeunits(packs[r])).to_numpy(),device='cuda') for r in TRAIN}
    for a in arms:
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed)
        net=SpectralResidual(a).cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.0008)
        best=np.inf
        tag=f'{a}_{seed}_{steps}'
        p=HERE/(tag+'.pt')
        logs=[];t0=time.perf_counter()
        for step in range(steps+1):
            rec=dict(step=step)
            if step%150==0 or step==steps:
                c,tab=validation(net,data,rows)
                rec['criterion']=c
                if step==0:assert np.array_equal(tab.mse.to_numpy(),tab.history.to_numpy())
                if c<best:
                    best=c
                    torch.save(dict(arm=a,seed=seed,steps=steps,selected_step=step,weights=net.state_dict()),p)
                    tab.to_csv(HERE/(tag+'_windows.csv.gz'),index=False)
            if step<steps:
                stat=[];loss=[]
                for r in TRAIN:
                    idx=rng.choice(len(priors[r]),4,p=priors[r])
                    x,z,y,h=take(data[r],idx)
                    u,f,d,q=net(x,z,h,True)
                    err=(u-y).square()
                    loss.append((err.flatten(1).mean(1)/units[r][idx]).mean())
                    stat.append(torch.stack([v.mean() for v in (err,err[:,:,:1],err[:,:,:5],err[:,:,-5:],
                         f.square(),d.square(),d*(y-h),q.imag.square())]))
                objective=torch.stack(loss).mean()
                opt.zero_grad()
                objective.backward()
                hidden=float(net.context[0].weight.grad.norm())
                if step==1:assert hidden>0
                rec.update(objective=float(objective),hidden_grad=hidden,grad=float(nn.utils.clip_grad_norm_(net.parameters(),3)))
                rec.update(zip(('mse','first','first5','last5','free_energy','direction_energy','direction_align','imag_energy'),
                               torch.stack(stat).mean(0).tolist()))
                opt.param_groups[0]['lr']=.0008 if step<steps*2/3 else .0002
                opt.step()
            logs.append(rec)
        pd.DataFrame(logs).to_csv(HERE/(tag+'_curve.csv'),index=False)
        obj=torch.load(p,map_location='cuda')
        net.load_state_dict(obj['weights'])
        val=validation(net,data,rows,emit=True)
        val.to_csv(HERE/(tag+'_leads.csv.gz'),index=False)
        files={p.name:file_hash(p) for p in [REV/'expanded_hist_affine_42_1200.pt',Path(__file__),HERE/'spectral_operator.py',*[(REV/f'{r}_identity.json') for r in data]]}
        receipt=dict(weights=file_hash(p),time=time.perf_counter()-t0,files=files,arm=a,seed=seed,steps=steps,selected_step=obj['selected_step'],criterion=best,params=sum(p.numel() for p in net.parameters()))
        (HERE/(tag+'_identity.json')).write_text(json.dumps(receipt,indent=2)+'\n')
        print(tag,best,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--arms',nargs='+',default=SpectralResidual.ARMS,choices=SpectralResidual.ARMS)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--steps',type=int,default=900)
    cfg=ap.parse_args()
    run(cfg.arms,cfg.seed,cfg.steps)

