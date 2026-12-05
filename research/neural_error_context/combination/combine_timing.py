"""Interleaved synchronized batch-one costs on source observations."""
import argparse
import numpy as np
import pandas as pd
import torch
import time
from combine_data import ROOT,device,source,features,Library,NAMES
from combine_model import CombinationSuite
from state_data import UNIT
from issue import Issue

@torch.inference_mode()
def main(reps):
    device();torch.set_num_threads(2)
    x,b,v,y,rows=source('source_selection');x=x[:2].cuda();b=b[:2].cuda();v=v[:2].cuda()
    s=CombinationSuite();q=Issue('strong')
    names=['H','empirical','cov6','synapse6','fforma6','stack6','fforma11','stack11','synapse11','constant11','native_and_direct']
    rng=np.random.default_rng(32);data=[]
    for j in range(3+reps):
        i=j%2;xx=x[i:i+1];bb=b[i:i+1];vv=v[i:i+1]
        for arm in rng.permutation(names):
            for mode in (('cached','from_X') if arm.endswith('11') else ('from_X',)):
                torch.cuda.synchronize();t=time.perf_counter()
                if arm=='native_and_direct':
                    y,z=q._prepare(xx)
                elif mode=='from_X' and arm.endswith('11'):
                    yy,z=q._prepare(xx);bb2=yy-UNIT*z[:,82:122].reshape_as(yy)
                    y=s.predict(xx,bb2,yy,[arm])[arm]
                else:y=s.predict(xx,bb,vv,[arm])[arm]
                torch.cuda.synchronize();ms=1000*(time.perf_counter()-t)
                if j>=3:data.append(dict(arm=arm,mode=mode,rep=j-3,ms=ms,backbone_calls=int(mode=='from_X' and (arm.endswith('11') or arm=='native_and_direct'))))
    d=pd.DataFrame(data);d.to_csv(ROOT/'combination_timing.csv',index=False)
    print(d.groupby(['arm','mode']).ms.median().to_string(),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--reps',type=int,default=20);main(ap.parse_args().reps)
