"""Retrospective mechanism diagnostics from issued fields. No changes to forecasts or model choice."""
import time
import h5py
import numpy as np
import pandas as pd
import torch
from research.reset_innovation.common import RAW,field,layout,rows
from .core import CFG,OUT,CACHE,configure,columns,gram,solve
from .validation import models
from .core import data

def powers(v):
    return [(v-v.mean(2,keepdim=True)).square().mean((2,3,4)),
            v.diff(dim=2).square().mean((2,3,4))]

def diagnose():
    records=[];assoc=[];age=[]
    for role in ("dev","test"):
        tickets=pd.read_csv(OUT/f"receipts-dipred-{role}.csv.gz").set_index(["file","window"])
        eff=pd.read_csv(OUT/f"effects-dipred-{role}.csv.gz")
        ag=pd.read_csv(OUT/f"ages-dipred-{role}.csv.gz")
        for row in rows(role):
            f=row["file"];start,n=layout(role,row)
            ar=np.load(CACHE/"issued"/"dipred"/role/(f+".npy"),mmap_mode="r")
            names=tickets.loc[(f,1)].methods.split()
            keep=[k for k in names if k.split("-")[0] in ["A","B","C","C_fixed","E"]]
            with h5py.File(RAW/f) as src:
                # Labels here enter retrospective power ratios only.
                for j in range(1,n):
                    y=field(src,start+20*(j+1))[None].cuda().double()
                    v=torch.from_numpy(ar[j,[names.index(k) for k in keep]].copy()).cuda().double()
                    a,b=powers(v);c,d=powers(y)
                    for i,k in enumerate(keep):
                        for ch in range(2):
                            records.append(dict(role=role,file=f,re=row["re"],window=j+1,arm=k,channel="uv"[ch],
                                dynamic_power=float(a[i,ch]),increment_power=float(b[i,ch]),
                                true_dynamic=float(c[0,ch]),true_increment=float(d[0,ch])))
            for (kind,seed),g in eff[eff.file==f].groupby(["kind","seed"]):
                assoc.append(dict(role=role,file=f,re=row["re"],kind=kind,seed=seed,
                    support_gain=g.support_gain.mean(),query_gain=g.query_gain.mean(),Q=g.query_Q.mean(),
                    A=(g.query_gain+g.query_Q).mean(),subset_variance=g.subset_variance.mean(),
                    positive_window_fraction=(g.query_gain>0).mean(),
                    within_file_similarity_gain_spearman=g.gram_distance.rank().corr(g.query_gain.rank())*-1))
            for arm,g in ag[(ag.file==f)&(ag.window>=14)].groupby("arm"):
                ages=[int(i) for s in g.ages for i in s.split()]
                age.append(dict(role=role,file=f,re=row["re"],arm=arm,age_min=min(ages),age_mean=np.mean(ages),
                                age_median=np.median(ages),age_max=max(ages),distance=g.distance.mean()))
    pd.DataFrame(records).to_csv(OUT/"posthoc-powers.csv.gz",index=False)
    pd.DataFrame(assoc).to_csv(OUT/"diagnostics.csv",index=False)
    pd.DataFrame(age).to_csv(OUT/"retrieval.csv",index=False)

def cost():
    nets=models("dipred");_,x,y=data("dipred","val")[0]
    times=[]
    for (kind,seed),(net,unit) in nets.items():
        hist=[];torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        start_bytes=torch.cuda.memory_allocated()
        for j,(v,target) in enumerate(zip(x,y)):
            torch.cuda.synchronize();t=time.perf_counter()
            z=net(v[None])[0].double();w=net.w0.double()
            if hist:
                s=torch.stack(hist).mean(0);w=solve(s[:,:16],s[:,16:],w,CFG["ridge"])
            delta=z@w*unit
            torch.cuda.synchronize();t2=time.perf_counter()
            g,c=gram(z,target.double()/unit);hist.append(torch.cat([g,c],1));hist=hist[-4:]
            torch.cuda.synchronize();t3=time.perf_counter()
            times.append(dict(kind=kind,seed=seed,window=j+2,predict_ms=(t2-t)*1000,reveal_ms=(t3-t2)*1000,
                         peak_extra_bytes=torch.cuda.max_memory_allocated()-start_bytes,
                         model_params=sum(p.numel() for p in net.parameters()),online_elements=w.numel(),
                         support_state_bytes=sum(t.numel()*t.element_size() for t in hist)))
    pd.DataFrame(times).to_csv(OUT/"benchmark.csv",index=False)
    print("checked powers and benchmarked",len(times),"warm issues")

if __name__=="__main__":
    configure()
    with torch.inference_mode():diagnose();cost()
