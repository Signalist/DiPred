"""Conditional overhead after the common physical seven-field issue, shared A100."""
import time
import numpy as np
import pandas as pd
import torch
from mix import HERE,ReverseMix
from issued import bundle
from issue_reverse import read,kind
from train_repair import load_reverse
from observer_field import prepared,output
from fit_state import device

@torch.no_grad()
def run():
    device();x,z,_=bundle('source_selection')['data'];x,z=x[:1].cuda(),z[:1].cuda()
    rev=load_reverse('expanded')
    calls={}
    for k in ('global','logit','ridge'):
        net=ReverseMix('expanded',k);calls[k]=lambda m=net:m.from_fields(x,z)
    for arm in ('signed','library','power','affine','direct'):
        n=read('expanded',arm)
        if arm in ('affine','direct'):calls[arm]=lambda m=n:m(x,z)
        else:calls[arm]=lambda m=n,a=arm:output(m,*prepared(x,z,rev,kind(a)))
    rows=[]
    for k,fn in calls.items():fn()
    rng=np.random.default_rng(124)
    for rep in range(12):
        for k in rng.permutation(list(calls)):
            torch.cuda.synchronize();t=time.perf_counter();calls[k]();torch.cuda.synchronize()
            rows.append(dict(repetition=rep,arm=k,ms=(time.perf_counter()-t)*1000))
    pd.DataFrame(rows).to_csv(HERE/'source_inference_timing.csv',index=False)
if __name__=='__main__':run()
