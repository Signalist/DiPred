"""Summarize the 3,042-parameter native-update comparison and verify its inference contract."""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from flow import Native,sha
from .data import Episodes
from .decoder_stage_message import ARMS,R,TAG,load,paths,release,stem
from .prefix_state_summary import baseline
from .simple_res_correspondence_score import load as reference
from .simple_res_dynamics import issue


def summarize(extra):
    report=[];paired=[]
    for seed in (42,7):
        tables={a:baseline(a,seed,extra) for a in ("simple","no_corrector","pool_fixed")}
        for a in ARMS:
            for action in (("normal","reverse") if a=="ordered" and not extra else ("normal",)):
                label=a if action=="normal" else f"{a}@{action}"
                tables[label]=pd.read_csv(R/(stem(a,seed,action,extra)+"_parts.csv.gz"))
        for b,d in tables.items():
            if b=="ordered":
                continue
            a=tables["ordered"];keys=["condition","file","origin","lo","hi"]
            f=a.merge(d[keys+["mse","within"]],on=keys,suffixes=("","_ref"),validate="one_to_one")
            for (lo,hi),z in f.groupby(["lo","hi"]):
                assert len(z)==(36 if extra else 24)
                byfile=z.groupby(["condition","file"])[["mse","mse_ref","within","within_ref"]].mean()
                if (lo,hi)==(21,200):paired.append(byfile.assign(control=b,seed=seed).reset_index())
                by=byfile.groupby(level=0).mean()
                for cond,v in [("equal_Re",by.mean()),*by.iterrows()]:
                    files=byfile if cond=="equal_Re" else byfile.xs(cond)
                    report.append(dict(seed=seed,control=b,condition=cond,lo=lo,hi=hi,mse=v.mse,ref_mse=v.mse_ref,
                                       gain_pct=100*(1-v.mse/v.mse_ref),within_pp=100*(v.within_ref-v.within)/v.mse_ref,
                                       better=int((files.mse<files.mse_ref).sum()),files=len(files)))
    stats=[]
    for b,group in pd.concat(paired).groupby("control"):
        f=group.groupby(["condition","file"])[["mse","mse_ref"]].mean()
        assert len(f)==12 and len(group)==24
        rng=np.random.default_rng(9304);r=[]
        for _,grouped in f.groupby(level=0):
            z=grouped.to_numpy();r.append(z[rng.integers(len(z),size=(10000,len(z)))].mean(1))
        a,m=np.mean(r,axis=0).T;lo,hi=np.percentile(100*(1-a/m),[2.5,97.5])
        v=f.groupby(level=0).mean().mean()
        stats.append(dict(control=b,gain_pct=100*(1-v.mse/v.mse_ref),lo_pct=lo,hi_pct=hi,
                          better=int((f.mse<f.mse_ref).sum()),files=len(f)))
    tag=f"{TAG}_{'extra' if extra else 'dev'}"
    pd.DataFrame(report).to_csv(R/f"{tag}_summary.csv",index=False)
    out=pd.DataFrame(stats);out.to_csv(R/f"{tag}_paired.csv",index=False)
    print(tag,out.round(3).to_string(index=False))


def audit(native,dev):
    rows=[]
    for seed in (42,7):
        x=dev.load(dev.cases(200,"dev")[:1],40)
        net,hs=load(native,"ordered",seed)
        seq=[]
        def called(_,args):
            if len(seq)%4==0:assert not args[0].count_nonzero()
            seq.append(int(args[1][0]))
        hook=native.net.net.register_forward_pre_hook(called)
        try:
            h,(p,d,m,s)=release(native,net,x[:,:,:20].contiguous(),"ordered")
            v,_=release(native,net,h,"ordered")
            assert torch.equal(h,p+d+m) and s.shape==p.shape
            g=torch.autograd.grad((v-x[:,:,40:]).square().mean(),h)[0]
            assert g.norm()>0
        finally:
            hook.remove()
        assert seq==[99,66,33,0]*2
        calls={}
        for arm in ARMS:
            best,last,_=paths(arm,seed)
            model=torch.load(last,map_location="cpu")
            assert model["step"]==960 and model["config"]["params"]==3042
            assert model["optimizer"]["state"] and model["config"]["schedules"]
            assert model["calls"]=={42:84384,7:84944}[seed]
            calls[arm]=model["calls"]
        rows.append(dict(seed=seed,gradient_norm=float(g.norm()),calls=seq,training_samples=calls,weight_sha256=hs,
                         weights_bytes=paths("ordered",seed)[0].stat().st_size))
    assert all(not p.requires_grad for p in native.net.parameters())
    (R/f"{TAG}_audit.json").write_text(json.dumps(rows,indent=2)+"\n")


@torch.inference_mode()
def cost(native,ds):
    pool,_=reference("long_pool_fixed",42,native);simple,_=reference("long_simple",42,native)
    stage,_=load(native,"ordered",42)
    h=ds.load(ds.cases(200,"dev")[:1],0).contiguous()
    arms=("simple","pool_fixed","ordered")
    def run(a):
        x=h
        for _ in range(10):
            if a=="ordered":x,_=release(native,stage,x,"ordered")
            else:x,_=issue(simple if a=="simple" else pool,native,x,"simple")
        return x
    for a in arms:
        for _ in range(3):run(a)
    results=[]
    for trial in range(15):
        i=trial%len(arms)
        for a in arms[i:]+arms[:i]:
            torch.cuda.synchronize();used=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
            s,e=(torch.cuda.Event(enable_timing=True) for _ in range(2))
            s.record();v=run(a);e.record();e.synchronize()
            results.append(dict(arm=a,trial=trial,h200_ms=s.elapsed_time(e),params=3042,weight_bytes=12168,
                                peak_mib=(torch.cuda.max_memory_allocated()-used)/2**20))
            del v
    pd.DataFrame(results).to_csv(R/f"{TAG}_runtime.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("summary","audit","cost"))
    p.add_argument("--extra",action="store_true")
    a=p.parse_args()
    if a.task=="summary":summarize(a.extra)
    else:
        native=Native();dev=Episodes("dipred","dev")
        (audit if a.task=="audit" else cost)(native,dev)
