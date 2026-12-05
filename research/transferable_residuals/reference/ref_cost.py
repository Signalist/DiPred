import argparse
import time
import numpy as np
import pandas as pd
import torch
from state_data import Native,UNIT,unpack,acquire
from fit_state import device,load_split,restored,WEIGHTS
from ref_model import ROOT,load_reference
@torch.inference_mode()
def main(a):
    device();raw=load_split('source_selection')
    x=raw['x'][:1].cuda();native=Native()
    direct=restored('direct_long',42)
    stats=torch.load(WEIGHTS/'normalization.pt',map_location='cuda')
    mods={arm:load_reference(arm,tag=a.tag) for arm in a.arms}
    def issue(arm):
        if arm=='native':return native(x)
        b,f,_,n=acquire(native,x);assert n==4
        v=b+UNIT*unpack(direct((f-stats['mean'])/stats['scale'])[0])
        if arm=='direct':return v
        return mods[arm](x,v)
    rows=[];rng=np.random.default_rng(8976)
    for rep in range(-2,16):
        for arm in rng.permutation(['native','direct',*a.arms]):
            torch.cuda.synchronize();start=time.perf_counter();issue(arm);torch.cuda.synchronize()
            if rep>=0:rows.append(dict(arm=arm,rep=rep,ms=1e3*(time.perf_counter()-start),b_calls=4))
    d=pd.DataFrame(rows);d.to_csv(ROOT/'ref_cost.csv',index=False)
    print(d.groupby('arm').ms.quantile([.1,.5,.9]).unstack())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arms',nargs='+',required=True);p.add_argument('--tag',default='');main(p.parse_args())
