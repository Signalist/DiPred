"""Interleaved batch-one end-to-end runtime. Every repetition starts at the real prefix."""
import argparse
import numpy as np
import pandas as pd
import torch
import time
from common import legal
from fit_state import load_split,restored,device
from state_data import acquire,unpack,UNIT
from point import Local,ROOT as JOINT
from fine_point import ROOT,load_fine
from fine_infer import FineForecast

@torch.inference_mode()
def measure():
    device()
    x=load_split('source_selection')['x'][:1].cuda()
    model=FineForecast('fine',42,'_long')
    diff=Local('difference').cuda().eval()
    diff.load_state_dict(torch.load(JOINT/'difference.pt')['weights'])
    heads={'difference':diff,'fine':model.point,'coarse':load_fine('coarse',42,tag='_long'),'physical':load_fine('physical',42,tag='_long'),
        'aware_fine':load_fine('aware_fine',42),'aware_physical':load_fine('aware_physical',42)}
    simple=restored('simple_fit',42)
    def issue(arm):
        if arm=='native': return model.native(x)
        b,f,_,calls=acquire(model.native,x)
        assert calls==4
        net=simple if arm=='simple' else model.direct
        base=b+UNIT*unpack(net((f-model.stats['mean'])/model.stats['scale'])[0])
        if arm in ('strong','simple'):return base
        z=legal(x,b,base)
        return base+(heads[arm](z) if arm=='difference' else heads[arm](z,f))
    names=['native','simple','strong',*heads]
    rng=np.random.default_rng(4023)
    rows=[]
    for block in range(-2,20):
        for arm in rng.permutation(names):
            torch.cuda.synchronize()
            start=time.perf_counter();issue(arm);torch.cuda.synchronize()
            if block>=0:rows.append(dict(block=block,arm=arm,batch=1,end_to_end_ms=(time.perf_counter()-start)*1000,backbone_trajectories=1,backbone_calls=4))
    d=pd.DataFrame(rows)
    d.to_csv(ROOT/'fine_cost_raw.csv',index=False)
    d.groupby('arm').end_to_end_ms.quantile([.1,.5,.9]).unstack().to_csv(ROOT/'fine_cost_summary.csv')
if __name__=='__main__':measure()
