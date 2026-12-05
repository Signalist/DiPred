"""Matched retrain of the observed-reference and prediction-reference parts of backcast images."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'reverse_observer'))
import argparse
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
import fit_spatial as base
from spatial_cycle import SpatialRepair
from issued import bundle
from fit_reverse import rates
from ordinary import makeunits
from fit_state import device
from state_data import file_hash
from physical_metrics import rows as metrics

def parts(aux):
    if aux.shape[1:3]!=(5,32):raise ValueError('invalid image layout')
    block=torch.arange(5,device=aux.device)[:,None]
    lag=torch.arange(4,device=aux.device)[None]
    in_x=(block+lag<4).repeat(1,6)
    mask=torch.cat((torch.ones((5,8),device=aux.device,dtype=torch.bool),in_x),1)[None,:,:,None,None]
    anchor=aux*mask
    own=aux*(~mask)
    return anchor,own

class Partial(SpatialRepair):
    def forward(self,x,fields,aux,center):
        a,b=parts(aux)
        return super().forward(x,fields,a if self.arm=='observed' else b,center)

def score(model,sets,meta,arm):
    out=[]
    with torch.no_grad():
        for r in base.VAL:
            for i in range(0,len(meta[r]),6):
                sl=slice(i,i+6)
                x,z,y,aux,c=base.batch(sets[r],sl)
                p=model(x,z,aux,c)
                for row in metrics(meta[r][sl],arm,p,y,c):out.append(dict(row,role=r))
    return out

def write_identity():
    records=dict(source={r:file_hash(base.HERE/(r+'_identity.json')) for r in base.TRAIN+base.VAL},
                 heads={a:file_hash(HERE/(a+'.pt')) for a in ('self','observed')},
                 center=file_hash(base.HERE/'expanded_affine_42_1200.pt'),
                 reverse=file_hash(base.HERE/'reverse_expanded.pt'),code=file_hash(Path(__file__)))
    (HERE/'identity.json').write_text(json.dumps(records,indent=2)+'\n')

def main():
    device()
    raw={r:bundle(r) for r in base.TRAIN+base.VAL};meta={r:q['rows'] for r,q in raw.items()}
    sets={r:[*v['data'],*base.data(r,'signed',v)] for r,v in raw.items()}
    ix=sets['source_selection'][3][:3].cuda()
    a,b=parts(ix)
    assert torch.equal(a+b,ix) and (a*b).abs().max()==0
    assert torch.equal(a[:,-1,8:],torch.zeros_like(a[:,-1,8:])) and b[:,0].abs().max()==0
    rates_by={r:rates(meta[r]) for r in base.TRAIN}
    units={r:torch.tensor(pd.DataFrame(meta[r]).domain.map(makeunits(raw[r])).to_numpy(),device='cuda') for r in base.TRAIN}
    records=[]
    for arm in ('observed','self'):
        seed=42;steps=1200
        rng=np.random.default_rng(seed);torch.manual_seed(seed)
        net=Partial(arm).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0008);best=np.inf;logs=[]
        path=HERE/(arm+'.pt')
        for k in range(steps+1):
            rec=dict(step=k)
            if k%150==0:
                value,tab=base.assess(net,sets,meta);rec['criterion']=value
                if k==0:assert np.array_equal(tab.mse.to_numpy(),tab.center.to_numpy())
                if value<best:
                    best=value;torch.save(dict(weights=net.state_dict(),arm=arm,budget=steps,selected=k,seed=seed),path)
                    tab.to_csv(HERE/(arm+'_windows.csv.gz'),index=False)
            if k<steps:
                losses=[];stats=[]
                for r in base.TRAIN:
                    idx=rng.choice(len(rates_by[r]),4,p=rates_by[r])
                    x,z,y,aux,c=base.batch(sets[r],idx)
                    p=net(x,z,aux,c)
                    err=(p-y).square();losses.append((err.flatten(1).mean(1)/units[r][idx]).mean())
                    stats.append(torch.stack([v.mean() for v in (err,err[:,:,:5],err[:,:,-5:],(p-c).square(),(p-c)*(y-c))]))
                loss=torch.stack(losses).mean();opt.zero_grad();loss.backward()
                rec['hidden_grad']=float(net.hist[0].weight.grad.norm())
                if k==1:assert rec['hidden_grad']>0
                rec['grad']=float(nn.utils.clip_grad_norm_(net.parameters(),3));rec['objective']=float(loss)
                rec.update(zip(('mse','first5','last5','energy','dot'),torch.stack(stats).mean(0).tolist()))
                opt.param_groups[0]['lr']=.0008 if k<steps*2/3 else .0002;opt.step()
            logs.append(rec)
        pd.DataFrame(logs).to_csv(HERE/(arm+'_curve.csv'),index=False)
        print(arm,best,flush=True)
        state=torch.load(path,map_location='cuda')
        net.load_state_dict(state['weights'])
        records+=score(net,sets,meta,arm)
        fixed=base.HERE/'spatial_signed_42_1200.pt'
        net.load_state_dict(torch.load(fixed,map_location='cuda')['weights'])
        records+=score(net,sets,meta,'full_masked_to_'+arm)
    for arm in ('signed','none','drift'):
        path=base.HERE/f'spatial_{arm}_42_1200.pt'
        net=SpatialRepair(arm).cuda().eval();net.load_state_dict(torch.load(path,map_location='cuda')['weights'])
        data=sets if arm!='drift' else {r:[*raw[r]['data'],*base.data(r,'drift',raw[r])] for r in base.VAL}
        records+=score(net,data,meta,arm)
    frame=pd.DataFrame(records);frame.to_csv(HERE/'physical_leads.csv.gz',index=False)
    frame['block']=((frame.lead-1)//4)+1
    g=frame.groupby(['role','domain','file','arm','block'])[['mse','dynamic','lag1','lag4','mean_field','dot','energy']].mean()
    g.to_csv(HERE/'file_blocks.csv.gz')
    g.groupby(['role','domain','arm','block']).mean().to_csv(HERE/'domain_blocks.csv')
    write_identity()
if __name__=='__main__':main()
