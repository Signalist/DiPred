"""Compare six-window gradient policies at fixed capacity, source schedules, and sampling budgets."""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from flow import Native
from .data import Episodes
from .prefix_state_summary import baseline
from .six_window_feedback import ARMS,R,TAG,initial,stem,unroll,paths,STEPS


def summary(extra):
    rows=[];all_files=[]
    for seed in (42,7):
        tables={a:baseline(a,seed,extra) for a in ("simple","pool_fixed","no_corrector")}
        for arm in ARMS:
            tables[arm]=pd.read_csv(R/f"{stem(arm,seed,extra)}_parts.csv.gz")
        for arm,controls in (("full",["simple_full","cut3","simple","pool_fixed","no_corrector"]),
                             ("cut3",["pool_fixed","simple_full"]),("simple_full",["simple"])):
            for c in controls:
                keys=["file","condition","origin","lo","hi"]
                z=tables[arm].merge(tables[c][keys+["mse","within"]],on=keys,validate="one_to_one",suffixes=("","_ref"))
                for (lo,hi),p in z.groupby(["lo","hi"]):
                    assert len(p)==(36 if extra else 24)
                    x=p.groupby(["condition","file"])[["mse","mse_ref","within","within_ref"]].mean()
                    if (lo,hi)==(21,200):all_files.append(x.assign(arm=arm,control=c,seed=seed).reset_index())
                    q=x.groupby(level=0).mean()
                    for cond,v in [("equal_Re",q.mean()),*q.iterrows()]:
                        group=x if cond=="equal_Re" else x.xs(cond)
                        rows.append(dict(arm=arm,control=c,seed=seed,condition=cond,lo=lo,hi=hi,
                            gain_pct=100*(1-v.mse/v.mse_ref),wave_pp=100*(v.within_ref-v.within)/v.mse_ref,
                            mse=v.mse,ref_mse=v.mse_ref,better=int((group.mse<group.mse_ref).sum()),files=len(group)))
    paired=[]
    for (arm,c),g in pd.concat(all_files).groupby(["arm","control"]):
        assert len(g)==24
        seedavg=g.groupby(["condition","file"])[["mse","mse_ref"]].mean()
        q=seedavg.groupby(level=0).mean().mean()
        rng=np.random.default_rng(7148);rep=[]
        for _,x in seedavg.groupby(level=0):
            v=x.to_numpy();rep.append(v[rng.integers(len(v),size=(10000,len(v)))].mean(1))
        a,b=np.mean(rep,axis=0).T
        l,h=np.percentile(100*(1-a/b),[2.5,97.5])
        paired.append(dict(arm=arm,control=c,gain_pct=100*(1-q.mse/q.mse_ref),lo_pct=l,hi_pct=h,
                           better=int((seedavg.mse<seedavg.mse_ref).sum()),files=len(seedavg)))
    cohort="extra" if extra else "dev"
    for v,name in ((rows,"summary"),(paired,"paired")):
        pd.DataFrame(v).to_csv(R/f"{TAG}_{cohort}_{name}.csv",index=False)
    print(cohort,pd.DataFrame(paired).round(3).to_string(index=False),flush=True)


def audit(n,ds):
    case=ds.cases(200,"dev")[0]
    trace=[];out=[]
    def verify(_,args):
        if len(trace)%4==0:assert args[0].count_nonzero()==0
        trace.append(int(args[1][0]))
    hook=n.net.net.register_forward_pre_hook(verify)
    try:
        for seed in (42,7):
            net,parent=initial(n,"full",seed)
            y=ds.load([case],120);prefix=y[:,:,:20].contiguous()
            sequences={}
            stats={}
            for arm in ("full","cut3"):
                trace.clear()
                outputs=list(unroll(net,n,prefix,0,arm))
                assert trace==[99,66,33,0]*6
                first=outputs[0][0];norms=[]
                for v,j in outputs:
                    loss=(v-y[:,:,20+20*j:40+20*j]).square().mean()
                    g,=torch.autograd.grad(loss,first,retain_graph=True,allow_unused=True)
                    norms.append(float(g.norm()) if g is not None else 0.)
                stats[arm]=norms
                sequences[arm]=[v.detach() for v,_ in outputs]
            assert all(torch.equal(a,b) for a,b in zip(sequences["full"],sequences["cut3"]))
            assert min(stats["full"])>0 and min(stats["cut3"][:3])>0 and stats["cut3"][3:]==[0.]*3
            calls=[]
            for arm in ARMS:
                _,f,_=paths(arm,seed)
                ck=torch.load(f,map_location="cpu")
                assert ck["step"]==STEPS and ck["optimizer"]["state"]
                calls.append((ck["calls"],ck["config"]["schedule"],ck["config"]["params"]))
            assert all(v==calls[0] for v in calls) and calls[0][2]==3042
            out.append(dict(seed=seed,parent=parent,training_calls=calls[0][0],schedule=calls[0][1],
                            exact_same_velocity=True,labels=trace,gradients=stats))
    finally:hook.remove()
    assert all(not p.requires_grad for p in n.net.parameters())
    (R/f"{TAG}_audit.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("task",choices=("summary","audit"))
    p.add_argument("--extra",action="store_true");a=p.parse_args()
    if a.task=="summary":summary(a.extra)
    else:audit(Native(),Episodes("dipred","dev"))
