"""Roll the estimated-error correction on its own releases, with the incumbent as experimental base."""
import argparse
import json
from time import perf_counter
import numpy as np
import pandas as pd
import torch

from .data import Episodes,ROOT,groups
from .full_residual_learned_tangent import ErrorEstimate,checkpoint
from .full_residual_native_tangent import linearized,wave
from .metrics import record
from .single_diffusion import SingleDiffusion
from .single_forecast import Forecast


class EstimatedDraw(SingleDiffusion):
    def begin(self,x,net,operation):
        self.x = x
        self.net = net
        self.operation = operation
        self.t = 0
        self.field = None
        self.old_h = None
        self.delta = None

    def draw(self,h,seeds=None,capture=False):
        if seeds is not None or capture:
            raise ValueError("expected the native zero-start release")
        if self.t:
            age = torch.full((len(h),),self.t//20,device=h.device)
            q = self.net(self.x,self.old_h,self.field,h,age)
            if self.operation=="copy":
                self.field,_ = super().draw(h)
                self.delta = q
            else:
                self.field,response = linearized(super().draw,h,q)
                self.delta = wave(response)
                if self.operation=="reverse":
                    self.delta=self.delta.flip(2)
        else:
            self.field,_ = super().draw(h)
        self.old_h = h
        self.t += 20
        return self.field,[]


class LearnedRelease:
    def __init__(self,mode,seed,scale,action="native"):
        self.model = Forecast()
        self.draw = EstimatedDraw(self.model.gain.path.native.native)
        self.model.gain.path.native = self.draw
        ck = torch.load(checkpoint(mode,seed),map_location="cuda")
        self.net = ErrorEstimate().cuda().eval()
        self.net.load_state_dict(ck["model"])
        self.alpha = ck["alpha"] if scale=="source_scale" else 1.
        self.operation = ("copy" if mode=="direct" else "tangent") if action=="native" else action

    @torch.inference_mode()
    def __call__(self,x,horizon,observe=None):
        g = self.model.gain
        self.draw.begin(x,self.net,self.operation)
        g.begin(x,horizon,self.model.mode)
        out=[]
        h=x
        for t in range(0,horizon,20):
            assert torch.equal(g.path.strong.h,h)
            state,features = g.predict(t,None,self.model.action)
            p = g.release(t,state,features,self.model.cal,self.model.w,self.model.action)
            h = p if t==0 else (p+self.alpha*self.draw.delta).contiguous()
            g.path.strong.h = h
            if observe is not None:
                observe(t,h)
            out.append(h)
        return torch.cat(out,2)


def scored(seed,modes):
    ds=Episodes("dipred","dev")
    cases=ds.cases(400,"dev")
    rows=[]
    for mode in modes:
        options=[("unit","native"),("source_scale","native")]
        if mode=="tangent":
            options.extend([("source_scale","copy"),("source_scale","reverse")])
        for scale,action in options:
            model=LearnedRelease(mode,seed,scale,action)
            arm=mode+"_"+scale+"_"+action
            out=[]
            for batch in groups(cases,4):
                seq=ds.load(batch,400)
                labels=[]
                def count(_,args):
                    labels.append(int(args[1][0]))
                def obs(t,h):
                    if not bool(h.isfinite().all()):
                        raise FloatingPointError((arm,t))
                    record(out,"dipred",seed,"dev",arm,batch,t,h,seq[:,:,t+20:t+40])
                hook=model.draw.native.net.net.register_forward_pre_hook(count)
                try:
                    model(seq[:,:,:20].contiguous(),400,obs)
                finally:
                    hook.remove()
                assert labels==[99,66,33,0]*20
            rows.append(pd.DataFrame(out).assign(mode=mode,scale=scale,action=action,alpha=model.alpha))
    d=pd.concat(rows,ignore_index=True)
    d.to_csv(ROOT/"results"/f"full_residual_learned_rollout_{seed}.csv.gz",index=False)
    return d


def summarize(d):
    ref=pd.read_csv(ROOT/"results/matched/full_residual_dev_400_corrected.csv.gz")
    keys=["file","condition","origin","t"]
    z=d.merge(ref[keys+["mse","dc"]],on=keys,suffixes=("","_ref"),validate="many_to_one")
    assert len(z)==len(d)
    z["gain"]=z.mse_ref-z.mse
    z["mean_gain"]=z.dc_ref-z.dc
    z["wave_gain"]=z.gain-z.mean_gain
    vals=["gain","mean_gain","wave_gain","mse_ref","mse"]
    rows=[]
    by=["arm","seed","alpha"]
    for lo,hi in ((1,20),(21,40),(21,200),(161,200),(201,400),(1,400)):
        f=z[(z.t>=lo-1)&(z.t<hi)].groupby(by+["condition","file"])[vals].mean()
        re=f.groupby(by+["condition"]).mean()
        macro=re.groupby(by).mean().assign(condition="equal_Re").set_index("condition",append=True)
        s=pd.concat((re,macro)).reset_index().assign(lo=lo,hi=hi)
        for k in vals[:3]:
            s[k+"_pct"]=100*s[k]/s.mse_ref
        rows.append(s)
    return pd.concat(rows,ignore_index=True)


@torch.inference_mode()
def cost(seed):
    ds=Episodes("dipred","dev")
    row=ds.cases(200,"dev")[0]
    x=ds.load([row],200)[:,:,:20].contiguous()
    results=[]
    for mode in ("direct","tangent","corrected"):
        model=Forecast() if mode=="corrected" else LearnedRelease(mode,seed,"source_scale")
        native=model.gain.path.native.native if mode=="corrected" else model.draw.native
        labels=[]
        def count(_,args):
            labels.append(int(args[1][0]))
        hook=native.net.net.register_forward_pre_hook(count)
        try:
            model(x,200)
        finally:
            hook.remove()
        assert labels==[99,66,33,0]*10
        times=[]
        for j in range(15):
            if j==3:
                torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            then=perf_counter()
            model(x,200)
            torch.cuda.synchronize()
            if j>=3:
                times.append((perf_counter()-then)*1000)
        results.append(dict(mode=mode,device=torch.cuda.get_device_name(),batch=1,horizon=200,
                            native_calls=len(labels),tangent_windows=9 if mode=="tangent" else 0,
                            additional_parameters=0 if mode=="corrected" else sum(p.numel() for p in model.net.parameters()),
                            extra_weight_bytes=0 if mode=="corrected" else checkpoint(mode,seed).stat().st_size,
                            median_ms=float(np.median(times)),p90_ms=float(np.percentile(times,90)),
                            peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20))
    (ROOT/"results"/f"full_residual_learned_cost_{seed}.json").write_text(json.dumps(results,indent=2)+"\n")
    print(results)


if __name__=="__main__":
    from wake_audit.evaluate import configure
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--cost",action="store_true")
    parser.add_argument("--modes",nargs="+",choices=("parent","direct","tangent"),default=["parent","direct","tangent"])
    args=parser.parse_args()
    configure("cuda")
    if args.cost:
        cost(args.seed)
    else:
        s=summarize(scored(args.seed,args.modes))
        s.to_csv(ROOT/"results"/f"full_residual_learned_rollout_summary_{args.seed}.csv",index=False)
        print(s.query('condition=="equal_Re" and lo==21 and hi==200')[["arm","gain_pct","mse"]].to_string(index=False))
