"""Postscore physical scale diagnostics, separate from registered comparisons."""
import json
import numpy as np
import pandas as pd
import torch
from ref_external import CACHE,ROOT
from state_data import file_hash
from evaluate import metrics
from ref_model import load_reference
from fit_state import device
@torch.inference_mode()
def main():
    device()
    r=json.loads((ROOT.parent/'foil_cache.json').read_text())
    m=load_reference('boundary_law',42,tag='_nominal')
    out=[]
    for row in r['records']:
        f=CACHE/'foil'/row['cache'];assert file_hash(f)==row['sha256']
        p=torch.load(f,map_location='cuda')
        x,y=p['x'],p['y'];h=x.mean(2,keepdim=True);last=x[:,:,-1:]
        e0=m.law(x[:,:,-3],x[:,:,-2],x[:,:,-1])
        for k in ('v','b','fno'):
            q=p[k];base,gain=__import__('ref_boundary').anchor(x,q,e0)
            d=m(x,q)-base
            def pwr(z):return z.square().mean((1,2,3,4))
            stats=dict(mean_baseline_mse=pwr(y-h),persistence_mse=pwr(y-last),backbone_mse=pwr(y-q),
                bare_boundary_mse=pwr(y-base),full_mse=pwr(y-base-d),prefix_fluctuation=pwr(x-h),future_displacement=pwr(y-h),
                ref_displacement=pwr(q-h),boundary_displacement=pwr(base-h),learned_shape_power=pwr(d),
                future_dynamic=pwr(y-y.mean(2,keepdim=True)),ref_dynamic=pwr(q-q.mean(2,keepdim=True)),
                gain_u=gain[:,0,0,0,0],gain_v=gain[:,1,0,0,0])
            arr=torch.stack(list(stats.values()),1).cpu().numpy()
            out.extend(dict(file=row['file'],group=row['group'],origin=o,q=k,**dict(zip(stats,vs))) for o,vs in zip(row['origins'],arr))
    d=pd.DataFrame(out);d.to_csv(ROOT/'foil_reference_context_windows.csv',index=False)
    cols=list(stats)
    g=d.groupby(['file','q'])[cols].mean().groupby('q').mean()
    g.to_csv(ROOT/'foil_reference_context.csv');print(g.to_string())
if __name__=='__main__':main()
