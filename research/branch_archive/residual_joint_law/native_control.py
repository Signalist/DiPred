"""Deterministic release and stochastic native sampler as a separate cost reference."""
import torch
import pandas as pd
from common import load
from state_data import Native
from fit_state import device,load_split
from scoring import ROOT,empirical_metrics,record

@torch.inference_mode()
def main():
    device()
    model=Native()
    rows=[]
    for role in ['source_selection','development','historical']:
        d=load(role)
        raw=load_split(role)
        assert raw['rows']==d['rows']
        for j in range(0,len(d['rows']),2):
            ix=slice(j,j+2)
            x,b=raw['x'][ix].cuda(),raw['b'][ix].cuda()
            v,e=d['base'][ix].cuda(),d['e'][ix].cuda()
            assert torch.allclose(model(x),b,atol=2e-6)
            meta=[dict(split=role,**r) for r in d['rows'][ix]]
            record(rows,[dict(r,arm='native_zero',members=1) for r in meta],empirical_metrics((b-v)[None],e))
            h=(x-model.mean)/model.std
            runs=[]
            # An independent generator stream per batch; repeat indices do not share iid draws.
            for k in range(4):
                inp=h.repeat(8,1,1,1,1)
                out=model.net.rollout(inp,seed=200000+j*4+k,sign=1)*model.std+model.mean
                runs.append(out.reshape(8,*x.shape)-v)
            draws=torch.cat(runs)
            for n in (1,4,8,32):
                record(rows,[dict(r,arm='native_random',members=n) for r in meta],empirical_metrics(draws[:n],e))
        print(role,flush=True)
    pd.DataFrame(rows).to_csv(ROOT/'native_windows.csv.gz',index=False)
if __name__=='__main__':main()
