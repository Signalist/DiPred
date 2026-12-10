"""Interleaved timing on one real window. Records every synchronized repetition."""
import time
import numpy as np
import pandas as pd
import torch
from queries import ROOT
from issue import Issue
from fit_state import load_split

@torch.inference_mode()
def main():
    x=load_split('source_selection')['x'][:1].cuda()
    methods={k:Issue(k) for k in ['strong','contrast','plain','white','correlated','joint','separable']}
    native=methods['strong'].native
    calls={}
    for arm,net in methods.items():
        if arm in ('plain','contrast','strong'):
            calls[(arm,0)]=lambda net=net:net.predict(x)
        else:
            for k in (1,4,8,32,64):
                calls[(arm,k)]=lambda net=net,k=k:net.sample(x,k,42)
    for k in (1,4,8,16,32):
        calls[('native',k)]=lambda k=k:native.net.rollout(((x-native.mean)/native.std).repeat(k,1,1,1,1),sign=1)*native.std+native.mean
    keys=list(calls)
    rng=np.random.default_rng(3804)
    rows=[]
    for rep in range(-4,30):
        for i in rng.permutation(len(keys)):
            key=keys[i]
            torch.cuda.synchronize()
            t=time.perf_counter()
            calls[key]()
            torch.cuda.synchronize()
            if rep>=0:rows.append(dict(rep=rep,arm=key[0],members=key[1],ms=1000*(time.perf_counter()-t)))
    pd.DataFrame(rows).to_csv(ROOT/'timing_raw.csv',index=False)
    pd.DataFrame(rows).groupby(['arm','members']).ms.agg(median_ms='median',p10=lambda s:s.quantile(.1),p90=lambda s:s.quantile(.9)).to_csv(ROOT/'timing.csv')
if __name__=='__main__':main()
