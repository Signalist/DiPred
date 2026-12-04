"""Measure spatial identification and score all fields on the same windows."""
import json
import numpy as np
import pandas as pd
import torch
from evaluate import metrics
from fit_state import device
from modes import ROOT as PARENT,Readout,physical
from prepare import CACHE,ROLES
from renewal import orthogonal
from transport import warp
from source_model import ROOT,Source,inputs,speeds,coefficients,transported

def selection(energy):
    # Fractional ties keep exactly 10% (up to whole-cell rounding).
    x=energy.flatten(-2)
    k=int(np.ceil(.1*x.size(-1)))
    cut=x.topk(k).values[...,-1:]
    hi=(x>cut).to(x.dtype)
    ties=(x==cut).to(x.dtype)
    return hi+ties*((k-hi.sum(-1,keepdim=True))/ties.sum(-1,keepdim=True).clamp_min(1))

def accuracy(d,e,hist_power):
    real=selection(e.square().sum(1))
    predicted=selection(d.square().sum(1))
    hsel=selection(hist_power).expand_as(real)
    denom=real.sum(-1)
    high=real.reshape_as(e[:,0]).unsqueeze(1)
    mag=e.square()
    correct=(d*e>0).float()+.5*(d*e==0).float()
    dot=(d*e).mean((1,3,4))
    power=d.square().mean((1,3,4))
    energy=e.square().mean((1,3,4))
    return dict(top_overlap=(real*predicted).sum(-1)/denom,
        past_variance_overlap=(real*hsel).sum(-1)/denom,
        signed_cos=dot/(power*energy).clamp_min(1e-25).sqrt(),
        energy_weighted_sign=(correct*mag).sum((1,3,4))/mag.sum((1,3,4)).clamp_min(1e-20),
        hotspot_sign=(correct*high).sum((1,3,4))/(2*denom),
        source_alignment=2*dot,source_energy=power,error_energy=energy)


def coverage(source,e,speed):
    # Same four-mode oracle computed only for diagnosis (after predictions).
    age=torch.arange(7,3,-1,device=e.device)
    rows=[]
    for t in range(11,20):
        old=source[:,:,t-7:t-3].transpose(1,2)
        basis=orthogonal(warp(old,speed[:,None]*age).flatten(2))
        err=e[:,:,t].flatten(1).double()
        coef=basis.double()@err.unsqueeze(2)
        rows.append((coef.square().sum((1,2))/err.size(1)).float())
    return torch.stack(rows,1)

@torch.inference_mode()
def process(d,role,arm,seed,assign,w_old,w_added):
    spatial,leadrows,windowrows=[],[],[]
    for fold in ([0,1,2] if role=='fit' else [-1]):
        ix=[i for i,row in enumerate(d['rows']) if role!='fit' or assign[row['file']]==fold]
        if arm=='published':
            net=Readout().cuda()
            ck=torch.load(PARENT/f'pixel_full_{seed}.pt')
        elif arm!='oracle':
            net=Source(arm).cuda()
            ck=torch.load(ROOT/f'{arm}_{fold}_{seed}.pt')
            assert set(ck['training_files']).isdisjoint(d['rows'][i]['file'] for i in ix)
        if arm!='oracle':
            net.load_state_dict(ck['model'])
            net.eval()
            scale=ck['scale'].cuda()
        for start in range(0,len(ix),12):
            ids=ix[start:start+12]
            base,y=[d[k][ids].cuda() for k in ('direct','truth')]
            e=y-base
            px=d['pixel_features'][ids].cuda()
            speed=speeds(px)
            if arm=='oracle':
                s=e
            elif arm=='published':
                s=physical(net(px/scale),None)
            else:
                s=net(inputs(px)/scale)
            transport=transported(s,speed,w_old)
            if arm=='oracle':
                fields={'carried':base+transport}
            else:
                fields={'current':base+s,'carried':base+transport,'combined':base+s+transported(s,speed,w_added),
                        'stationary':base+transported(s,torch.zeros_like(speed),w_old)}
            if arm=='oracle':
                fields.update({a:d[a][ids].cuda() for a in ('native','simple','direct')})
            hp=physical(px[:,:,0],None).square().sum(1).mean(1,keepdim=True)
            acc=accuracy(s,e,hp)
            cap=coverage(s,e,speed)
            if arm!='oracle':
                misplaced=accuracy(s.roll(32,-1),e,hp)
                acc['misplaced_overlap']=misplaced['top_overlap']
                acc['misplaced_sign']=misplaced['energy_weighted_sign']
            seq=torch.stack(list(acc.values()),-1).cpu().numpy()
            cap=cap.cpu().numpy()
            for idx,values,capvals,c in zip(ids,seq,cap,speed.tolist()):
                key=dict(split=role,**d['rows'][idx],fold=fold,arm=arm,seed=seed,speed=c)
                spatial.extend(dict(**key,lead=t+1,oracle_covered=capvals[t-11] if t>=11 else np.nan,
                                    **dict(zip(acc,row))) for t,row in enumerate(values))
            for action,pred in fields.items():
                ms,ts=metrics(pred,y,base)
                delta=pred-base
                alignment=(2*e*delta).mean((1,3,4))
                energy=delta.square().mean((1,3,4))
                ms.update(alignment=alignment.mean(1),late9=ts[:,11:].mean(1),eligible=ts[:,7:].mean(1),
                          spatial_x_mse=(pred.diff(dim=-1)-y.diff(dim=-1)).square().mean((1,2,3,4)))
                stats=torch.stack(list(ms.values()),1).cpu().numpy()
                seq=torch.stack((ts,alignment,energy),2).cpu().numpy()
                for idx,vals,leads in zip(ids,stats,seq):
                    key=dict(split=role,**d['rows'][idx],fold=fold,arm=arm,seed=seed,action=action)
                    windowrows.append(dict(**key,**dict(zip(ms,vals))))
                    leadrows.extend(dict(**key,lead=t+1,mse=a,alignment=b,energy=c) for t,(a,b,c) in enumerate(leads))
    for suffix,data in [('space',spatial),('frames',leadrows),('windows',windowrows)]:
        pd.DataFrame(data).to_csv(ROOT/f'{role}_{arm}_{seed}_{suffix}.csv.gz',index=False)

if __name__=='__main__':
    device()
    assign=json.loads((ROOT/'folds.json').read_text())
    old=coefficients()
    added=coefficients(target='after_source')
    for role in ROLES:
        d=torch.load(CACHE/(role+'.pt'))
        process(d,role,'oracle',42,assign,old,added)
        for seed in ((42,) if role=='fit' else (42,7,109)):
            for arm in (('local','point') if role=='fit' else ('local','point','published')):
                process(d,role,arm,seed,assign,old,added)
        print(role,len(d['rows']),flush=True)
