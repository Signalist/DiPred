"""Interleaved synchronized end-to-end and cached transform timing on the same real window."""
import argparse
import time
import pandas as pd
import numpy as np
import torch
from coupled_model import ROOT
from coupled_issue import CoupledIssue
from fit_state import device, load_split
from issue import Issue


@torch.inference_mode()
def main(arms, repeats):
    device()
    x=load_split('source_selection')['x'][:1].cuda()
    mine={a:CoupledIssue(a) for a in arms}
    baselines={a:Issue(a) for a in ('strong','correlated','joint')}
    v,z=next(iter(mine.values())).backbone._prepare(x)
    s=next(iter(mine.values())).prior.law.scale(z)
    operations={}
    for arm,m in mine.items():
        operations[arm,'full']=lambda m=m:m.sample(x,32,103)
        def cached(m=m):
            e=m.prior.sample(s,32,torch.Generator(device='cuda').manual_seed(103))
            return v+(m.net.sample(z,s,e) if m.net is not None else e)
        operations[arm,'cached']=cached
    for arm,old in baselines.items():
        operations[arm,'full']=(lambda m=old:m.predict(x)) if arm=='strong' else (lambda m=old:m.sample(x,32,103))
    rng=np.random.default_rng(2407)
    raw=[]
    keys=list(operations)
    for rep in range(-3,repeats):
        for i in rng.permutation(len(keys)):
            key=keys[i]
            torch.cuda.synchronize()
            start=time.perf_counter()
            result=operations[key]()
            torch.cuda.synchronize()
            if rep>=0:raw.append(dict(arm=key[0],scope=key[1],rep=rep,ms=(time.perf_counter()-start)*1000))
            del result
    t=pd.DataFrame(raw)
    t.to_csv(ROOT/'coupled_timing_raw.csv',index=False)
    t.groupby(['arm','scope']).ms.agg(median='median',p10=lambda x:x.quantile(.1),p90=lambda x:x.quantile(.9)).to_csv(ROOT/'coupled_timing.csv')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arms',nargs='+',default=['mixed','haarscore','pixelscore'])
    p.add_argument('--repeats',type=int,default=20)
    args=p.parse_args()
    main(args.arms,args.repeats)
