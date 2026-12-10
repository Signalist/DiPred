"""Attribute the local-versus-fixed MSE difference to crossing times and other cells."""
import json
import numpy as np
import torch
import pandas as pd
from fit_state import device
from fit_wave import data
from wave_model import ROOT,restore
from score_wave import bounds,first_cross

@torch.inference_mode()
def main():
    device()
    rows=[]
    for task in ('prefix','future'):
        floor=torch.tensor(json.loads((ROOT/f'{task}_band.json').read_text()),device='cuda')[None,:,None,None,None]
        for role in ('source_selection','development','historical'):
            x,y,meta=data(role,task)
            for seed in (42,7,109):
                fixed,local=(restore(task,a,seed) for a in ('fixed','local'))
                for i in range(0,len(y),8):
                    ix=slice(i,i+8)
                    args=[v[ix] for v in x]
                    h=args[0]
                    mean,band=bounds(h,floor)
                    reference=mean if task=='prefix' else args[-1]
                    anchor=h[:,:,-1:]-reference[:,:,:1]
                    valid=anchor.abs()>=band
                    target=y[ix]
                    t=target.size(2)
                    crossed=first_cross(target-reference,anchor.sign(),band)[:,:,None]
                    time=torch.arange(1,t+1,device=h.device)[None,None,:,None,None]
                    near=(crossed<=t)&((crossed-time).abs()<=1)&valid
                    a,b=fixed(*args),local(*args)
                    d=b-a
                    for tag,mask in [('near',near),('other',valid&~near),('ambiguous',~valid)]:
                        mask=mask.expand_as(target)
                        def rate(field):
                            return (field*mask).mean((1,2,3,4))
                        stats=dict(fraction=mask.float().mean((1,2,3,4)),fixed=rate((target-a).square()),
                                   local=rate((target-b).square()),alignment=rate(2*(target-a)*d),
                                   energy=rate(d.square()))
                        arr=torch.stack(list(stats.values()),1).cpu().numpy()
                        rows.extend(dict(task=task,split=role,seed=seed,**r,region=tag,**dict(zip(stats,vals))) for r,vals in zip(meta[ix],arr))
    pd.DataFrame(rows).to_csv(ROOT/'event_energy.csv.gz',index=False)

if __name__=='__main__':
    main()
