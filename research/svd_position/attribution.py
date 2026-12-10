"""Check regional alignment, spatial bands, and temporal increments on real starts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from research.structured_residual.core import SOURCE_PROTOCOL
from .evaluate import STATE, initialize, predict, read_source
from .export import choose_methods
from .losses import PROTOCOL as P
from .summarize import bootstrap

STRIDE=40


def contributions(target, change, mask=None):
    if mask is None:
        mask=1
    q=(abs(change)**2)*mask
    base=(abs(target)**2)*mask
    a=(target.conj()*change).real*mask
    return np.stack([value.mean((-2,-1)) for value in (base,a,q)],axis=-1)


@torch.no_grad()
def estimate(args):
    record, cache, raw = args
    starts, base, fields=read_source(record,cache,raw)
    selected=starts[::STRIDE]
    indices = selected[:,None] + torch.arange(40)
    hist, truth=fields[:,indices].transpose(0,1).contiguous().split(20,dim=2)
    b=base[selected]
    r=(truth-b).numpy()
    b_np=b.numpy()
    du_y,du_x=np.gradient(b_np[:,0],axis=(-2,-1))
    dv_y,dv_x=np.gradient(b_np[:,1],axis=(-2,-1))
    energy=du_y**2+du_x**2+dv_y**2+dv_x**2
    active=energy>=np.quantile(energy,.9,axis=(-2,-1),keepdims=True)
    h,w=r.shape[-2:]
    radius=np.hypot(np.fft.fftfreq(h)[:,None],np.fft.fftfreq(w))
    spec_r=np.fft.fft2(r,axes=(-2,-1),norm='ortho')
    methods={('Native',0):None,**STATE['models']}
    rows=[]
    for (name,seed),item in methods.items():
        if item is None:
            d=np.zeros_like(r)
        else:
            d=predict(item,hist,b)[0].numpy()
        spec_d=np.fft.fft2(d,axes=(-2,-1),norm='ortho')
        terms={
            'strong_predicted_shear':contributions(r,d,active[:,None]),
            'other_predicted_shear':contributions(r,d,(~active)[:,None]),
            'low_frequency':contributions(spec_r,spec_d,radius<.0625),
            'mid_frequency':contributions(spec_r,spec_d,(radius>=.0625)&(radius<.1875)),
            'high_frequency':contributions(spec_r,spec_d,radius>=.1875),
            'one_frame_difference':contributions(np.diff(r,axis=2),np.diff(d,axis=2)),
        }
        for label,value in terms.items():
            aggregate=value.mean(0)
            for ch in range(2):
                for lead,(base_cost,a,q) in enumerate(aggregate[ch],start=2 if label=='one_frame_difference' else 1):
                    rows.append(dict(trajectory=record['file'],group=record['group'],method=name,seed=seed,
                                     lead=lead,channel='uv'[ch],region=label,origins=len(selected),
                                     base=base_cost,a=a,q=q,mse=base_cost-2*a+q))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('run','cache','raw','stats'):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    methods=set(choose_methods(args.run))|{'P2-time.rho.0.03'}
    observed={(m,s) for m in methods if m!='Native' for s in P['seeds']}
    test=json.loads(SOURCE_PROTOCOL.read_text())['records']['test']
    items=[(r,args.cache,args.raw) for r in test]
    with ProcessPoolExecutor(max_workers=3,initializer=initialize,initargs=(args.run,args.cache,6,'cpu',observed)) as pool:
        table=pd.DataFrame([row for item in pool.map(estimate,items) for row in item])
    table.to_csv(args.stats/'mechanism_by_track_lead.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    fields=table.groupby(['method','region','trajectory'])[['base','a','q','mse']].mean()
    summary=[]
    for (name,region),v in fields.groupby(level=['method','region']):
        ref=fields.loc[('B.rho.0',region)].mse.to_numpy()
        a,b,c=bootstrap(ref,v.mse.to_numpy())
        summary.append(dict(method=name,region=region,**v.mean().to_dict(),gain_vs_B=a,lower95=b,upper95=c))
    pd.DataFrame(summary).to_csv(args.stats/'mechanism_paired.csv',index=False)


if __name__=='__main__':
    main()
