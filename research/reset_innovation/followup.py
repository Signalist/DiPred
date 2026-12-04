"""Source-motivated complementarity, factorization and untruncated numerical checks."""
import time
import numpy as np
import pandas as pd
import torch
from .common import PRIMARY,OUT,WEIGHTS,LAM,previous,configure,write_json,digest
from .matched import stats,fits,eye

def run(back):
    gs,val=stats(back);g=sum(gs);ck=previous(back)
    idx=list(range(1441))+list(range(1481,1521));m=g[idx][:,idx];v=val[idx][:,idx];s=ck["scale"]
    d=1441;logs=[];best=float("inf");start=time.perf_counter()
    for lam,w,rank in fits(m,d,slice(d,None)):
        def mse(t):
            return float((t[d:,d:].diagonal()-2*(w*t[:d,d:]).sum(0)+(w*(t[:d,:d]@w)).sum(0)).mean()/t[0,0])*s*s
        score=mse(v)
        logs.append(dict(back=back,ridge=lam,rank=rank,train_mse=mse(m),val_mse=score,fit_seconds=time.perf_counter()-start))
        if score<best:
            best=score;state=dict(method="combined",ridge=lam,bias=w[0].float().cpu(),wz=w[1:721].float().cpu(),
                wr=w[721:1081].float().cpu(),we=w[1081:].float().cpu(),scale=s,mu=ck["mu"],parameters=d*40)
    torch.save(state,WEIGHTS/f"{back}-combined.pt");pd.DataFrame(logs).to_csv(OUT/f"combined-{back}.csv",index=False)
    # Solve the full-rank normal equations without a rank cut, in the same coordinates.
    idx=list(range(1081))+list(range(1481,1521))
    m=g[idx][:,idx]/g[0,0];v=val[idx][:,idx]/val[0,0]
    full=torch.linalg.solve(m[:1081,:1081],m[:1081,1081:])
    aux=torch.linalg.solve(m[:721,:721],m[:721,721:])
    t=torch.cat([-aux,eye(400)],0);partial=t.T@m@t
    trans=torch.linalg.solve(partial[:360,:360],partial[:360,360:])
    delta=torch.cat([aux[:,360:]-aux[:,:360]@trans,trans])-full
    write_json(OUT/f"full-rank-fwl-{back}.json",dict(condition=float(torch.linalg.cond(m[:1081,:1081])),
        output_rms_train=float(((delta*(m[:1081,:1081]@delta)).sum()/40).clamp_min(0).sqrt())*s,
        output_rms_val=float(((delta*(v[:1081,:1081]@delta)).sum()/40).clamp_min(0).sqrt())*s))
    for k in (1,4,12):
        path=WEIGHTS/f"{back}-innovation{k}.pt";w=torch.load(path)
        if "transfer" not in w:continue
        weight=w.pop("transfer");u,sv,vh=torch.linalg.svd(weight[1:].double(),full_matrices=False)
        w.update(left=(u[:,:k]*sv[:k]).float(),right=vh[:k].float(),offset=weight[0])
        assert (w["left"]@w["right"]-weight[1:]).abs().max()<1e-4
        torch.save(w,path)
if __name__=="__main__":
    configure()
    for b in PRIMARY:run(b)
    write_json(OUT/"lock.json",dict(weights={p.name:digest(p) for p in sorted(WEIGHTS.glob("*.pt"))},
           criteria="Smallest source validation physical MSE; no held labels used; OLS diagnostic separate.",
           source_followup="Earlier observation competitive on source; fit joint earlier observation + residual once. Low-rank probes use factored filters. No neural expansion."))
