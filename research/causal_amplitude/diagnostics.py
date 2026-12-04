"""Describe direction stability across complete validation Re; benchmark individual policies."""
import json
import sys
import time
import pandas as pd
import torch
from .source import OUT, rows, columns, configure, package
from .adapt import Stream, setup

def run(back):
    m=setup(back)
    steps=json.loads((OUT/f"steps-{back}.json").read_text())
    covs={};means={};counts={}
    re_by_file={r["file"]:r["re"] for r in rows("val")}
    timings=[]
    for i,(file,h,b,p,y) in enumerate(package(back,"val")):
        re=re_by_file[file]
        e=columns(y[1:]-p[1:]).double()
        z=e.flatten(0,1)
        covs[re]=covs.get(re,0)+z.T@z
        means[re]=means.get(re,0)+e.sum(0)
        counts[re]=counts.get(re,0)+len(e)
        if i!=0:continue
        for family,step in steps.items():
            stream=Stream(m,{family:(family,step)})
            for j in range(len(h)):
                torch.cuda.synchronize();start=time.perf_counter()
                stream.issue(h[j:j+1],b[j:j+1],p[j:j+1])
                torch.cuda.synchronize();ts=time.perf_counter()
                stream.reveal(y[j:j+1]);torch.cuda.synchronize()
                end=time.perf_counter()
                if j>1:timings.append(dict(arm=family,window=j+1,issue_ms=(ts-start)*1000,
                    reveal_ms=(end-ts)*1000,adaptive_parameters=stream.weights[family].numel() if step else 0))
    diag=[]
    for re,C in covs.items():
        mean=means[re]/counts[re]
        cov=C/(2048*counts[re])
        for label,mat in [("raw",cov),("remove_time_mean_at_site",cov-mean.T@mean/2048)]:
            for norm in ("physical","source_channel_rms"):
                src=pd.read_csv(OUT/f"directions-{back}.csv").iloc[0]
                s=cov.new_tensor([src.sigma_u,src.sigma_v]).repeat_interleave(20) if norm!="physical" else torch.ones_like(cov[0])
                ev,v=torch.linalg.eigh(mat/s[:,None]/s)
                basis=v[:,-1];physical=torch.nn.functional.normalize(basis*s,dim=0)
                diag.append(dict(re=re,center=label,metric=norm,u_loading=float(basis[:20].square().sum()),
                    physical_cosine_old=float(abs(physical@m["dirs"]["historical"][:,0])),
                    physical_cosine_source_var=float(abs(physical@m["dirs"]["variance"][:,0])),
                    projected_old=float((m["dirs"]["historical"].T@mat@m["dirs"]["historical"])/cov.trace()),
                    top_fraction_in_selected_metric=float(ev[-1]/ev.sum())))
    pd.DataFrame(diag).to_csv(OUT/f"stability-{back}.csv",index=False)
    d=pd.DataFrame(timings)
    d.to_csv(OUT/f"single-policy-cost-{back}.csv",index=False)
    print(back,d.groupby("arm")[["issue_ms","reveal_ms","adaptive_parameters"]].median().to_string(),flush=True)

if __name__=="__main__":
    configure()
    with torch.inference_mode():run(sys.argv[1])
