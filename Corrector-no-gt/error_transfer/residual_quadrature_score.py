"""Compare independently rolled out phase and amplitude policies on matched files."""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from flow import Native
from .data import Episodes
from .prefix_state_summary import baseline
from .residual_quadrature_closed import ARMS,R,TAG,paths,read,release,stem
from .residual_quadrature_data import carrier
from .simple_res_correspondence_score import load
from .simple_res_dynamics import issue


def summary(stage,extra):
    rows=[];data=[];wave=[]
    for seed in (42,7):
        refs={a:baseline(a,seed,extra) for a in ("no_corrector","simple","pool_fixed")}
        arms=[(a,"normal") for a in ARMS]
        if stage=="closed" and not extra:arms.extend(("phase",m) for m in ("reset","reverse","no_phase"))
        for a,m in arms:
            tag=a if m=="normal" else f"{a}@{m}"
            base=stem(a,seed,12,stage,extra,m)
            refs[tag]=pd.read_csv(R/(base+"_parts.csv.gz"))
            d=pd.read_csv(R/(base+"_phase.csv.gz")).query("20<=t<200")
            vals=["change_mse","q_change_mse","phase_amp","in_phase_amp"]
            g=d.groupby(["condition","file"])[vals].mean().groupby(level=0).mean()
            for c,r in [("equal_Re",g.mean()),*g.iterrows()]:
                wave.append(dict(seed=seed,arm=tag,condition=c,change_pct=100*(1-r.change_mse/r.q_change_mse),**r.to_dict()))
        for a,c in [("phase",x) for x in refs if x!="phase"]+[("amplitude","simple"),("amplitude","pool_fixed")]:
            keys=["file","condition","origin","lo","hi"]
            b=refs[a].merge(refs[c][keys+["mse","within"]],on=keys,validate="one_to_one",suffixes=("","_ref"))
            for (lo,hi),z in b.groupby(["lo","hi"]):
                assert len(z)==(36 if extra else 24)
                f=z.groupby(["condition","file"])[["mse","mse_ref","within","within_ref"]].mean()
                if (lo,hi)==(21,200):data.append(f.assign(seed=seed,arm=a,control=c).reset_index())
                s=f.groupby(level=0).mean()
                for cond,v in [("equal_Re",s.mean()),*s.iterrows()]:
                    g=f if cond=="equal_Re" else f.xs(cond)
                    rows.append(dict(seed=seed,arm=a,control=c,condition=cond,lo=lo,hi=hi,mse=v.mse,ref_mse=v.mse_ref,
                        gain_pct=100*(1-v.mse/v.mse_ref),within_pp=100*(v.within_ref-v.within)/v.mse_ref,
                        better=int((g.mse<g.mse_ref).sum()),files=len(g)))
    paired=[]
    for (a,c),x in pd.concat(data).groupby(["arm","control"]):
        f=x.groupby(["condition","file"])[["mse","mse_ref"]].mean()
        assert len(x)==24 and len(f)==12
        rng=np.random.default_rng(165)
        boot=[]
        for _,group in f.groupby(level=0):
            z=group.to_numpy();boot.append(z[rng.integers(len(z),size=(10000,len(z)))].mean(axis=1))
        u,v=np.mean(boot,axis=0).T;lo,hi=np.percentile(100*(1-u/v),[2.5,97.5])
        e=f.groupby(level=0).mean().mean()
        paired.append(dict(arm=a,control=c,gain_pct=100*(1-e.mse/e.mse_ref),lo_pct=lo,hi_pct=hi,
                          better=int((f.mse<f.mse_ref).sum()),files=len(f)))
    p=f"{TAG}_{stage}_{'extra' if extra else 'dev'}"
    for a,b in ((rows,"summary"),(paired,"paired"),(wave,"change")):
        pd.DataFrame(a).to_csv(R/f"{p}_{b}.csv",index=False)
    print(p,pd.DataFrame(paired).round(3).to_string(index=False),flush=True)


def audit(n,ds):
    rows=[]
    for seed in (42,7):
        pool,_=load("long_pool_fixed",seed,n);pool.requires_grad_(False)
        m,_,_=read("phase",seed,12,"closed")
        batch=ds.load(ds.cases(200,"dev")[:1],40);prefix=batch[:,:,:20].contiguous()
        trace=[]
        def count(_,args):
            if len(trace)%4==0:assert args[0].count_nonzero()==0
            trace.append(int(args[1][0]))
        hook=n.net.net.register_forward_pre_hook(count)
        try:
            h,s,q,_=release(n,pool,m,prefix,None)
            v,*_=release(n,pool,m,h,s)
            grads=torch.autograd.grad((v-batch[:,:,40:]).square().mean(),(h,s))
            assert min(g.norm() for g in grads)>0 and trace==[99,66,33,0]*2
        finally:hook.remove()
        t=torch.arange(20,device="cuda",dtype=torch.float64)*torch.pi/10
        src=t.cos().view(1,1,20,1,1)
        u,w=carrier(src,src)
        expected=t.sin().reshape_as(w)/(src.square().mean()+.12**2).sqrt()
        assert torch.allclose(w,expected,rtol=1.e-9,atol=1.e-9)
        assert float((u*w).abs().mean())>0 and (u*w).mean().abs()<1.e-12
        output={}
        for a in ARMS:
            f,last,_=paths(a,seed,12)
            ck=torch.load(last,map_location="cpu")
            output[a]=dict(calls=ck["calls"],plan=ck["config"]["plan"],params=ck["config"]["params"],selected_bytes=f.stat().st_size)
        assert len({(d["calls"],d["plan"],d["params"]) for d in output.values()})==1
        rows.append(dict(seed=seed,native_trace=trace,history_grad=float(grads[0].norm()),state_grad=float(grads[1].norm()),
                         phase_test_error=float((w-expected).abs().max()),logical_state_bytes=s.numel()*s.element_size(),arms=output))
    assert all(not p.requires_grad for p in n.net.parameters())
    (R/f"{TAG}_audit.json").write_text(json.dumps(rows,indent=2)+"\n")


@torch.inference_mode()
def cost(n,ds):
    pool,_=load("long_pool_fixed",42,n);simple,_=load("long_simple",42,n)
    nets={a:read(a,42,12,"closed")[0] for a in ARMS}
    x=ds.load(ds.cases(200,"dev")[:1],0).contiguous()
    def run(a):
        h=x;state=None
        for _ in range(10):
            if a in nets:h,state,*_=release(n,pool,nets[a],h,state)
            else:h,_=issue(pool if a=="pool_fixed" else simple,n,h,"simple")
        return h
    arms=["simple","pool_fixed",*ARMS];rows=[]
    for a in arms:
        for _ in range(3):run(a)
    for i in range(15):
        j=i%len(arms)
        for a in arms[j:]+arms[:j]:
            torch.cuda.synchronize()
            base=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
            s,e=(torch.cuda.Event(enable_timing=True) for _ in range(2))
            s.record();y=run(a);e.record();e.synchronize()
            model=[pool,nets[a]] if a in nets else [pool if a=="pool_fixed" else simple]
            num=sum(t.numel() for m in model for t in m.parameters())
            rows.append(dict(arm=a,trial=i,h200_ms=s.elapsed_time(e),peak_mib=(torch.cuda.max_memory_allocated()-base)/2**20,
                             params=num,weight_bytes=num*4))
            del y
    d=pd.DataFrame(rows);d.to_csv(R/f"{TAG}_runtime.csv",index=False)
    print(d.groupby("arm").median(numeric_only=True).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("task",choices=("summary","audit","cost"))
    p.add_argument("--stage",choices=("common","closed"),default="closed")
    p.add_argument("--extra",action="store_true");a=p.parse_args()
    if a.task=="summary":summary(a.stage,a.extra)
    else:(audit if a.task=="audit" else cost)(Native(),Episodes("dipred","dev"))
