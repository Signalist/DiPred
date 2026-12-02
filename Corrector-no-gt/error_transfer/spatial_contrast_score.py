"""Pair autonomous scores and audit the learned spatial readout."""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from flow import Native
from .data import Episodes
from .prefix_state_summary import baseline
from .simple_res_correspondence_score import load as official
from .simple_res_dynamics import issue
from .spatial_contrast import ARMS,R,TAG,load,neighbor,paths,release,stem


def paired(extra):
    rows=[];effects=[];byfile=[]
    cohort="extra" if extra else "dev"
    for seed in (42,7):
        refs={a:baseline(a,seed,extra) for a in ("simple","pool_fixed","no_corrector")}
        records={}
        cases=[(a,"normal") for a in ARMS]
        if not extra:cases.extend([("signed","identity"),("signed","reset")])
        for arm,mode in cases:
            a=arm if mode=="normal" else f"{arm}@{mode}"
            key=stem(arm,seed,extra,mode)
            refs[a]=pd.read_csv(R/f"{key}_parts.csv.gz")
            records[a]=pd.read_csv(R/f"{key}_changes.csv.gz")
        for control in refs:
            if control=="signed":continue
            a,b=refs["signed"],refs[control]
            keys=["file","condition","origin","lo","hi"]
            x=a.merge(b[keys+["mse","within"]],on=keys,validate="one_to_one",suffixes=("","_ref"))
            for (lo,hi),p in x.groupby(["lo","hi"]):
                assert len(p)==(36 if extra else 24)
                per=p.groupby(["condition","file"])[["mse","mse_ref","within","within_ref"]].mean()
                if (lo,hi)==(21,200):byfile.append(per.assign(control=control,seed=seed).reset_index())
                re=per.groupby(level=0).mean()
                for cond,v in [("equal_Re",re.mean()),*re.iterrows()]:
                    f=per if cond=="equal_Re" else per.xs(cond)
                    rows.append(dict(seed=seed,control=control,lo=lo,hi=hi,condition=cond,
                                      gain_pct=100*(1-v.mse/v.mse_ref),wave_pp=100*(v.within_ref-v.within)/v.mse_ref,
                                      better=int((f.mse<f.mse_ref).sum()),files=len(f),mse=v.mse,ref_mse=v.mse_ref))
        for a,frame in records.items():
            for region,p in frame.query("20<=t<200").groupby("region"):
                vals=["estimate_mse","direct_mse","unchanged_mse","gain_same_input"]
                g=p.groupby(["condition","file"])[vals].mean().groupby(level=0).mean()
                for c,v in [("equal_Re",g.mean()),*g.iterrows()]:
                    effects.append(dict(seed=seed,arm=a,region=region,condition=c,
                        change_explained_pct=100*(1-v.estimate_mse/v.unchanged_mse),
                        change_over_direct_pct=100*(1-v.estimate_mse/v.direct_mse),
                        estimate_mse=v.estimate_mse,direct_mse=v.direct_mse,one_step_gain=v.gain_same_input))
    boot=[]
    for control,g in pd.concat(byfile).groupby("control"):
        f=g.groupby(["condition","file"])[["mse","mse_ref"]].mean()
        assert len(f)==12 and len(g)==24
        ref=f.groupby(level=0).mean().mean()
        rng=np.random.default_rng(20261202);r=[]
        for _,z in f.groupby(level=0):
            a=z.to_numpy();r.append(a[rng.integers(len(a),size=(10000,len(a)))].mean(1))
        a,b=np.mean(r,axis=0).T;lo,hi=np.percentile(100*(1-a/b),[2.5,97.5])
        boot.append(dict(control=control,gain_pct=100*(1-ref.mse/ref.mse_ref),p025=lo,p975=hi,
                         better=int((f.mse<f.mse_ref).sum()),files=len(f)))
    for z,name in ((rows,"summary"),(effects,"changes"),(boot,"paired")):
        pd.DataFrame(z).to_csv(R/f"{TAG}_{cohort}_{name}.csv",index=False)
    print(cohort,pd.DataFrame(boot).round(3).to_string(index=False),flush=True)


def audit(native,ds):
    out=[]
    for seed in (42,7):
        net,checksum=load(native,"signed",seed)
        assert all(not q.requires_grad for q in native.net.parameters())
        x=ds.load(ds.cases(200,"dev")[:1],60);first=x[:,:,:20].contiguous()
        calls=[]
        def measure(_,args):
            if len(calls)%4==0:assert args[0].count_nonzero()==0
            calls.append(int(args[1][0]))
        hook=native.net.net.register_forward_pre_hook(measure)
        try:
            h,state,(base,p)=release(native,net,first,None,"signed")
            assert torch.equal(h,base)
            h,state,_=release(native,net,h,state,"signed")
            v,*_=release(native,net,h,state,"signed")
            g,m=torch.autograd.grad((v-x[:,:,60:]).square().mean(),(h,state))
        finally:hook.remove()
        assert calls==[99,66,33,0]*3 and min(g.norm(),m.norm())>0
        field=torch.zeros_like(state).requires_grad_()
        test=neighbor(net,field)
        spatial=torch.autograd.grad(test[0,0,0,10,26],field)[0]
        kernel=spatial[0,0,0,9:12,25:28].detach().cpu()
        assert int(spatial.count_nonzero())==9 and abs(float(kernel.sum())-1)<1.e-6
        # Constant spatial fields preserve their value on interior points and replicated boundaries.
        with torch.no_grad():
            constant=torch.ones_like(field)
            torch.testing.assert_close(neighbor(net,constant),constant)
        info={}
        for arm in ARMS:
            best,end,_=paths(arm,seed)
            c=torch.load(end,map_location="cpu")
            assert c["calls"]=={42:84384,7:84944}[seed] and c["optimizer"]["state"]
            info[arm]=dict(calls=c["calls"],parameters=c["config"]["params"],selected_size=best.stat().st_size)
        out.append(dict(seed=seed,weight=checksum,calls=calls,history_gradient=float(g.norm()),
                        state_gradient=float(m.norm()),spatial_kernel=kernel.tolist(),arm_info=info))
    (R/f"{TAG}_audit.json").write_text(json.dumps(out,indent=2)+"\n")


@torch.inference_mode()
def cost(n,ds):
    pool,_=official("long_pool_fixed",42,n);simple,_=official("long_simple",42,n)
    nets={a:load(n,a,42)[0] for a in ARMS}
    x=ds.load(ds.cases(200,"dev")[:1],0).contiguous()
    def run(a):
        h=x;s=None
        for _ in range(10):
            if a in nets:h,s,_=release(n,nets[a],h,s,a)
            else:h,_=issue(pool if a=="pool_fixed" else simple,n,h,"simple")
        return h
    names=["simple","pool_fixed",*ARMS];out=[]
    for a in names:
        for _ in range(3):run(a)
    for i in range(15):
        r=i%len(names)
        for a in names[r:]+names[:r]:
            torch.cuda.synchronize();before=torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record();h=run(a);end.record();end.synchronize()
            out.append(dict(arm=a,trial=i,h200_ms=start.elapsed_time(end),
                peak_mib=(torch.cuda.max_memory_allocated()-before)/2**20,n_params=3042,parameter_bytes=12168))
            del h
    df=pd.DataFrame(out);df.to_csv(R/f"{TAG}_runtime.csv",index=False)
    print(df.groupby("arm").median(numeric_only=True).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("task",choices=("pair","audit","cost"))
    p.add_argument("--extra",action="store_true");a=p.parse_args()
    if a.task=="pair":paired(a.extra)
    else:
        n=Native();ds=Episodes("dipred","dev")
        (audit if a.task=="audit" else cost)(n,ds)
