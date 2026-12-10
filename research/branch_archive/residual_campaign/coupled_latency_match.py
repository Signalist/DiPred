"""Choose baseline ensemble size by nearest median runtime to the 32-member candidate before reading scores."""
import numpy as np
import pandas as pd
import torch
import time
from coupled_model import ROOT
from coupled_issue import CoupledIssue
from fit_state import device,load_split
from issue import Issue
from queries import ROOT as OLD


@torch.inference_mode()
def run():
    device()
    x=load_split('source_selection')['x'][:1].cuda()
    all_models={a:Issue(a) for a in ('correlated','joint','separable')}
    cand=CoupledIssue('haarscore')
    operations={('haarscore',32):lambda:cand.sample(x,32,861)}
    for arm,net in all_models.items():
        for k in [8,32,64]:
            operations[(arm,k)]=lambda n=net,k=k:n.sample(x,k,861)
    keys=list(operations)
    rng=np.random.default_rng(295)
    raw=[]
    for rep in range(-3,25):
        for i in rng.permutation(len(keys)):
            key=keys[i]
            torch.cuda.synchronize()
            start=time.perf_counter()
            out=operations[key]()
            torch.cuda.synchronize()
            ms=1000*(time.perf_counter()-start)
            if rep>=0:raw.append(dict(rep=rep,arm=key[0],members=key[1],ms=ms))
            del out
    r=pd.DataFrame(raw)
    r.to_csv(ROOT/'coupled_matched_timing_raw.csv',index=False)
    t=r.groupby(['arm','members']).ms.median().reset_index()
    target=t[t.arm=='haarscore'].ms.iloc[0]
    t['absolute_log_ratio']=np.log(t.ms/target).abs()
    winner=t.loc[t.groupby('arm').absolute_log_ratio.idxmin()].copy()
    out=[]
    for row in winner.itertuples(index=False):
        for split in ['source_selection','development','historical']:
            if row.arm=='haarscore':p=ROOT/f'coupled_haarscore_42_{split}_queries.csv.gz'
            else:p=OLD/f'{"flow" if row.arm=="correlated" else "base"}_{split}_queries.csv.gz'
            df=pd.read_csv(p)
            df=df[(df.arm==row.arm)&(df.members==row.members)]
            assert set(df['query'])=={1,2,3,4,5,6}
            out.append(dict(arm=row.arm,members=row.members,median_ms=row.ms,relative_cost=row.ms/target,split=split,
                            normalized_crps=df.groupby('file').normalized_crps.mean().mean()))
    pd.DataFrame(out).to_csv(ROOT/'coupled_matched_latency.csv',index=False)


if __name__=='__main__':run()
