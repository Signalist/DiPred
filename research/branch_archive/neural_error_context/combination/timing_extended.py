"""Actual batch-one latency from X, including the one common four-evaluation issue."""
import argparse,time
import numpy as np
import pandas as pd
import torch
from combine_data import ROOT,device,source,legal
from state_data import UNIT
from issue import Issue
from spectral_history import SpectralHistory
from bank_twelve import TwelfthCombination
from weighted_twelve import WeightedTwelve
from dense_combine import DenseCombination

@torch.inference_mode()
def time_methods(track):
    device();torch.set_num_threads(2)
    x,b,v,*_=source('source_selection');x=x[:2].cuda();v=v[:2].cuda();b=b[:2].cuda()
    issuer=Issue('strong');hist=SpectralHistory()
    funcs={'spectral_history':lambda x,b,v:hist(x),'stack12':TwelfthCombination('stack12',track),
           'fforma12':TwelfthCombination('fforma12',track),'weighted12_42':WeightedTwelve(track,42)}
    if track=='matched':funcs['dense_stress']=DenseCombination('stress')
    else:funcs['dense_multi']=DenseCombination('multi')
    rng=np.random.default_rng(900);raw=[]
    for j in range(23):
        i=j%2;xx=x[i:i+1]
        for name in rng.permutation(list(funcs)):
            for mode in (('from_X',) if name=='spectral_history' else ('from_X','cached')):
                torch.cuda.synchronize();start=time.perf_counter();bb,vv=b[i:i+1],v[i:i+1]
                calls=int(mode=='from_X' and name!='spectral_history')
                if calls:
                    vv,z=issuer._prepare(xx);bb=vv-UNIT*z[:,82:122].reshape_as(vv)
                pred=funcs[name](xx,bb,vv)
                torch.cuda.synchronize();ms=1000*(time.perf_counter()-start)
                if j>=3:raw.append(dict(arm=name,mode=mode,rep=j-3,ms=ms,backbone_calls=calls,denoise=4*calls))
    d=pd.DataFrame(raw);d.to_csv(ROOT/f'extended_{track}_timing.csv',index=False);print(d.groupby(['arm','mode']).ms.median().to_string(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('track',choices=['matched','multi']);time_methods(p.parse_args().track)
