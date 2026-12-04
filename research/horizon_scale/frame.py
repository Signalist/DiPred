"""Supplementary, post hoc frame-to-frame readout at the requested 20-to-200 setting."""
import numpy as np
import pandas as pd
import torch
from research.structured_residual.core import Native
from .analyze import geometry, pairs, VAL, meanframe
from .data import OUT, CFG, DEVICE, setup, get, save_json
from .train import fit, delta
from .evaluate import Record, restore, moments


def run():
    l = 200
    tr, va = get('fit',l), get('selection',l)
    paths = [OUT/'z-frame'/str(seed) for seed in CFG['seeds']]
    for seed, path in zip(CFG['seeds'], paths):
        if not (path/'fit.json').exists():
            fit('frame',224,.0004,seed,l,tr,va,path)
    del tr,va
    (h,b,y),ids,_ = get('assessment',l)
    native=Native(device=DEVICE)
    rows=[]
    with torch.no_grad():
        for seed,path in zip(CFG['seeds'],paths):
            net=restore(path)
            for route in ('open','closed'):
                rec=Record('frame','assessment',l,route,seed,ids)
                for i in range(0,len(ids),8):
                    sl=slice(i,i+8)
                    if route=='open':
                        z=b[sl]+delta(net,h[sl],b[sl])
                    else:
                        out=[];raws=[]
                        for j in range(l//20):
                            raw=b[sl,0] if not j else native(out[-1].contiguous())
                            raws.append(raw)
                            out.append(raw+delta(net,h[sl],torch.stack(raws,1))[:,-1])
                        z=torch.stack(out,1)
                    rec.issue(range(i,i+len(z)),b[sl],z);rec.score(y[sl],b[sl],z)
                rec.finish()
                v=np.concatenate(rec.arr)
                for band,x in [('all',v),('1-20',v[:,:,:20]),('21-40',v[:,:,20:40]),('41-100',v[:,:,40:100]),('101-200',v[:,:,100:])]:
                    t=pd.DataFrame(x.mean((1,2)),columns=VAL)
                    t['file']=[case[0] for case in ids]
                    rows.append(meanframe(t,['file']).assign(seed=seed,arm=route,band=band))
            # Directly perturb every frame except one; the selected output must be identical.
            base=b[:1].clone()
            before=delta(net,h[:1],base)
            base+=.03
            base[0,4,:,6]=b[0,4,:,6]
            after=delta(net,h[:1]+.02,base)
            assert torch.equal(before[0,4,:,6],after[0,4,:,6])
    t=pd.concat(rows);t.to_csv(OUT/'frame-trajectory.csv.gz',index=False)
    native=t[t.arm=='open'].copy()
    native['arm']='Native';native['mse']=native.base;native[['direction','energy']]=0.
    t=pd.concat([t,native])
    ref=pd.read_csv(OUT/'open/assessment/trajectory.csv.gz')
    ref=ref[(ref.L==l)&(ref.arm=='direct')&(ref.panel=='full')].copy()
    t=pd.concat([t,ref])
    summary=geometry(meanframe(t,['arm','band']))
    summary.to_csv(OUT/'frame-summary.csv',index=False)
    out=[]
    for band,g in t.groupby('band'):
        out.extend(dict(band=band,**r) for r in pairs(g,['Native','direct']))
    pd.DataFrame(out).to_csv(OUT/'frame-paired.csv',index=False)
    save_json(OUT/'frame-check.json',dict(seeds=CFG['seeds'],fixed_target_lead=87,other_inputs_intervened=True))
    print(summary[summary.band=='all'][['arm','gain','rho','amp']].to_string(index=False))


if __name__=='__main__':setup();run()
