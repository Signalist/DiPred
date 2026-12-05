"""Batch-one synchronized native-only latency of each reverse traversal, separated from field banks."""
import time, pandas as pd, numpy as np, torch
from sv_paths import HERE,source
from flow import Native
from fit_state import device
from native_vjp import Sensitivity
from tangent import tangent

def main():
    device();d=source('source_selection');n=Native();obj=Sensitivity(n);data=[];rng=np.random.default_rng(945)
    for r in range(-3,15):
        j=max(r,0);x=d['x'][j:j+1].cuda();bank=d['bank'][j:j+1].cuda()
        for mode in rng.permutation(['primal','vjp','jvp']):
            torch.cuda.synchronize();start=time.perf_counter()
            if mode=='primal':n(x)
            elif mode=='jvp':tangent(n,x)
            else:
                q,b,_=obj.graph(x);torch.cuda.synchronize();ft=time.perf_counter()-start;t=[];obj.adjoints(q,b,bank,t)
            torch.cuda.synchronize();total=time.perf_counter()-start
            if r>=0:data.append(dict(sample=j,mode=mode,forward_or_dual_ms=(ft if mode=='vjp' else total)*1e3,early_vjp_ms=t[0]*1e3 if mode=='vjp' else 0,late_vjp_ms=t[1]*1e3 if mode=='vjp' else 0,total_ms=total*1e3))
    pd.DataFrame(data).to_csv(HERE/'native_batch1_cost.csv',index=False)
if __name__=='__main__':main()
