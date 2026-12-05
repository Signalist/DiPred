import json
import time
import numpy as np
import pandas as pd
import torch
from history import ROOT
from infer import restore
from fit_state import device,load_split
from checks import two_forecast
from state_data import file_hash

@torch.inference_mode()
def main():
    device()
    raw=load_split('source_selection');x=raw['x'][0:1].cuda();x2=raw['x'][1:2].cuda()
    weights=torch.load(ROOT/'global_lag.pt',map_location='cuda')
    m={'mean':lambda x:x.mean(2,keepdim=True).expand_as(x),'last':lambda x:x[:,:,-1:].expand_as(x),'prefix_two_ols':lambda x:two_forecast(x)[0]}
    def lag(h):
        v=h.mean(2,keepdim=True);return v+torch.einsum('bcshw,cst->bcthw',h-v,weights)
    m['global_lag']=lag
    for arm in ('backtest','no_backtest','direct','backtest_modal','kernel_calibrated','kernel_analytic'):
        m[arm]=restore(arm)
    out=[];rng=np.random.default_rng(2026)
    for j in range(45):
        for k in rng.permutation(list(m)):
            torch.cuda.synchronize();t=time.perf_counter();y=m[k](x if j%2 else x2);torch.cuda.synchronize()
            if j>=5:out.append(dict(rep=j-5,arm=k,ms=(time.perf_counter()-t)*1000,params=sum(p.numel() for p in m[k].parameters()) if isinstance(m[k],torch.nn.Module) and k!='kernel_analytic' else (800 if k=='global_lag' else 0),calls_backbone=0))
    t=pd.DataFrame(out);t.to_csv(ROOT/'timings.csv',index=False)
    print(t.groupby('arm')[['ms','params']].median().to_string())
if __name__=='__main__':main()
