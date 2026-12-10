"""Predict a 20-frame field using the deep features of one frozen issue."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from capture_bottleneck import issue,load
from condition_issue import Native,STEPS,directions,native_defaults
from issue_centres import CHOICES,load_centres,means,observed
from issue_history_response import PureHistory
from kinematics_data import physical
from latent_probe import ARMS,OUT,REGULARIZATION,ROOT,extract,infer
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from train_prefix import configure


class Forecaster:
    def __init__(self,fold,domain,arm,reg,marginal=False):
        self.pure=PureHistory(fold)
        self.domain=domain
        self.arm=arm
        self.native=Native()
        self.marginal=marginal
        blob=OUT/f"readouts_{domain}_{fold}_{reg:g}.pt"
        assert read_json(OUT/"receipt.json")["products"][blob.name]==sha_file(blob)
        self.weights=torch.load(blob,map_location="cuda",weights_only=False)
        self.steps=[]

    @torch.no_grad()
    def read(self,x,h,p,c,zero,b,stages,rate):
        r=torch.full((len(x),),rate,device=x.device)
        inputs=extract(x,h,p,c,zero,b,stages,r)
        delta=infer(*inputs,self.weights[self.arm],self.arm)
        if self.marginal:
            delta=delta-infer(*inputs,self.weights["physical"],"physical")
        return (c+delta).cpu()

    @torch.no_grad()
    def __call__(self,x,rate):
        assert x.shape[1:]==(2,20,32,64) and rate in (1,2) and x.isfinite().all()
        native_defaults()
        torch.cuda.synchronize()
        start=perf_counter()
        self.steps.clear()
        hook=self.native.net.net.register_forward_pre_hook(lambda _,args:self.steps.append(int(args[1][0])))
        try:
            b,stages=issue(self.native,x)
        finally:
            hook.remove()
        assert tuple(self.steps)==STEPS
        p=torch.stack([m(x,rate) for m in self.pure.path.strict]).mean(0)
        assert self.pure.path.native is None and self.pure.path.center.issue.native is None
        assert all(not m.source.spatial.engine.steps for m in self.pure.path.strict)
        if self.domain=="measured":
            u=physical(self.pure.path.center(x)[0])
            h=self.pure.point(x,u,p,rate)
            secant=self.pure.secant(x,rate,directions(x,self.pure.path.helper)["aligned"])
            n,z=means((x,b,[{"rate":rate} for _ in x]),h,p,u,secant,self.pure.fold,self.pure.path.helper)
            c,zero=h+n,h+z
        else:
            h=c=zero=p
        output=self.read(x,h,p,c,zero,b,stages,rate)
        torch.cuda.synchronize()
        self.millis=(perf_counter()-start)*1000
        return output


@torch.no_grad()
def audit():
    scores=[]
    for domain in CHOICES:
        a,_=observed(domain)
        c=load_centres(domain)
        s=load(domain)
        assert a["rows"]==c["rows"]==s["rows"]
        f=Forecaster(0,domain,"deep",REGULARIZATION[0])
        _,held=fold_arrays(a["rows"],FOLDS[0])
        for rate in (1,2):
            j=next(i for i in held if a["rows"][i]["rate"]==rate)
            k=slice(j,j+1)
            x=a["x"][k].cuda().contiguous()
            p=torch.stack([v["strict_full"][k] for v in a["pred"].values()]).mean(0).cuda()
            b=a["shared"]["native"][k].cuda()
            m={key:s[key][k].cuda() for key in ("deep","skip","clean")}
            if domain=="measured":
                h=c["anchor"][k].cuda()
                center=h+c["mean_native"][k].cuda()
                zero=h+c["mean_history"][k].cuda()
            else:
                h=center=zero=p
            online=f(x,rate)
            cached=f.read(x,h,p,center,zero,b,m,rate)
            error=(cached-online).abs()
            displaced={**m,"deep":m["deep"].roll((2,4),(-2,-1))}
            changed=(f.read(x,h,p,center,zero,b,displaced,rate)-cached).square().mean().sqrt()
            scores.append(dict(domain=domain,file=a["rows"][j]["file"],rate=rate,native_steps=len(f.steps),
                           elapsed_ms=f.millis,peak_m_s=error.max().item(),rms_m_s=error.square().mean().sqrt().item(),
                           fixed_weights_displaced_rms_m_s=changed.item()))
    t=pd.DataFrame(scores)
    assert t.native_steps.eq(4).all() and t.rms_m_s.lt(8e-5).all()
    assert t.fixed_weights_displaced_rms_m_s.gt(0).all()
    path=ROOT/"online.csv"
    t.to_csv(path,index=False)
    write(ROOT/"online.json",dict(code=sha_file(__file__),fits=sha_file(OUT/"receipt.json"),
          table=sha_file(path),new_denoises=int(t.native_steps.sum()),target_reads=0))
    print(t.to_string(index=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed",type=Path,nargs="?")
    p.add_argument("predicted",type=Path,nargs="?")
    p.add_argument("--audit",action="store_true")
    p.add_argument("--fold",type=int,choices=range(len(FOLDS)),default=0)
    p.add_argument("--domain",choices=CHOICES,default="measured")
    p.add_argument("--rate",choices=(1,2),type=int,default=2)
    p.add_argument("--arm",choices=ARMS[:-1],default="deep")
    p.add_argument("--regularization",choices=REGULARIZATION,type=float,default=REGULARIZATION[0])
    p.add_argument("--marginal",action="store_true")
    a=p.parse_args()
    configure()
    torch.set_num_threads(4)
    if a.audit:
        audit()
        return
    if a.observed is None or a.predicted is None:
        p.error("two NumPy paths are required")
    x=torch.as_tensor(np.load(a.observed,allow_pickle=False),device="cuda",dtype=torch.float32)
    assert x.shape==(2,20,32,64)
    f=Forecaster(a.fold,a.domain,a.arm,a.regularization,a.marginal)
    np.save(a.predicted,f(x[None].contiguous(),a.rate)[0].numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
