"""Issue a trained rotating-state Corrector from a single physical observation."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from condition_issue import Native,STEPS as NATIVE_STEPS,directions,native_defaults,native_map
from episode_data import Support
from fit_rotating import ARMS,OUT,ROOT,SEEDS,STEPS,model,model_input
from issue_centres import CHOICES,load_centres,means,observed
from issue_history_response import PureHistory
from issue_prospective_band import Forecaster
from kinematics_data import physical
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from train_prefix import configure


class Issue:
    def __init__(self,fold,domain,arm,seed=42):
        self.domain=domain
        self.arm=arm
        self.history=PureHistory(fold) if domain=="measured" or arm=="history" else None
        self.native=Native() if domain=="measured" and arm!="history" else None
        self.full=Forecaster() if domain=="numerical" and arm!="history" else None
        self.support=Support()
        self.steps=[]
        if self.native is not None:
            self.pre=self.native.net.net.register_forward_pre_hook(lambda _,a:self.steps.append(int(a[1][0])))
        f=OUT/("screen" if seed==42 else "multi")/f"{domain}_{fold}_{seed}_{arm}"
        proof=read_json(f.parent/"receipt.json")
        assert proof["fits"][f.name]==sha_file(f/"receipt.json")
        self.model=model(f,STEPS[-1])

    @torch.no_grad()
    def design(self,x,rate):
        self.steps.clear()
        if self.full is not None:
            shared,candidates=self.full(x,rate)
            proxy=torch.stack([q["strict_full"] for q in candidates.values()]).mean(0).cuda()
            self.steps=list(self.full.spatial.engine.steps)
            return candidates["42"]["full"].cuda(),proxy,shared["native"].cuda()
        history=self.history.path
        proxy=torch.stack([m(x,rate) for m in history.strict]).mean(0)
        assert history.native is None and history.center.issue.native is None
        assert all(not m.source.spatial.engine.steps for m in history.strict)
        if self.domain=="numerical":
            return proxy,proxy,proxy
        if self.native is None:
            native=proxy
        else:
            v=(x-self.native.mean)/self.native.std
            native=native_map(self.native,v,torch.zeros_like(v))
        raw=physical(history.center(x)[0])
        anchor=self.history.point(x,raw,proxy,rate)
        secant=self.history.secant(x,rate,directions(x,history.helper)["aligned"])
        delta=means((x,native,[{"rate":rate} for _ in x]),anchor,proxy,raw,secant,self.history.fold,history.helper)
        base=anchor+delta[int(self.native is None)]
        return base,proxy,native

    @torch.no_grad()
    def read(self,x,base,p,b,rate):
        r=torch.full((len(x),),rate,device=x.device)
        out=self.model(*model_input(x,base,p,b,r,self.support),self.arm)[0]
        return (base+out).cpu()

    @torch.no_grad()
    def __call__(self,x,rate):
        assert x.shape[1:]==(2,20,32,64) and rate in (1,2) and x.isfinite().all()
        native_defaults()
        torch.cuda.synchronize()
        start=perf_counter()
        base,proxy,native=self.design(x,rate)
        assert tuple(self.steps)==(() if self.arm=="history" else tuple(NATIVE_STEPS))
        predicted=self.read(x,base,proxy,native,rate)
        torch.cuda.synchronize()
        self.millis=(perf_counter()-start)*1000
        return predicted


@torch.no_grad()
def audit():
    results=[]
    for domain in CHOICES:
        p,_=observed(domain)
        c=load_centres(domain)
        assert p["rows"]==c["rows"]
        _,held=fold_arrays(p["rows"],FOLDS[0])
        for arm in ("k4","history"):
            m=Issue(0,domain,arm)
            for rate in (1,2):
                j=next(i for i in held if p["rows"][i]["rate"]==rate)
                o=slice(j,j+1)
                x=p["x"][o].cuda().contiguous()
                proxy=torch.stack([v["strict_full"][o] for v in p["pred"].values()]).mean(0).cuda()
                native=proxy if arm=="history" else p["shared"]["native"][o].cuda()
                if domain=="measured":
                    b=(c["anchor"][o]+c["mean_history" if arm=="history" else "mean_native"][o]).cuda()
                else:
                    b=proxy if arm=="history" else p["pred"]["42"]["full"][o].cuda()
                online=m(x,rate)
                cached=m.read(x,b,proxy,native,rate)
                e=(online-cached).abs()
                results.append(dict(arm=arm,domain=domain,file=p["rows"][j]["file"],rate=rate,denoises=len(m.steps),
                                    millis=m.millis,rms_m_s=e.square().mean().sqrt().item(),peak_m_s=e.max().item()))
    t=pd.DataFrame(results)
    assert sorted(t.denoises.tolist())==[0,0,0,0,4,4,4,4] and t.rms_m_s.lt(1e-4).all(),t
    path=ROOT/"online.csv"
    t.to_csv(path,index=False)
    write(ROOT/"online.json",dict(code=sha_file(__file__),weights=sha_file(OUT/"screen/receipt.json"),
          table=sha_file(path),new_denoises=int(t.denoises.sum()),target_reads=0))
    print(t.to_string(index=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed",type=Path,nargs="?")
    p.add_argument("forecast",type=Path,nargs="?")
    p.add_argument("--domain",choices=CHOICES,default="measured")
    p.add_argument("--rate",type=int,choices=(1,2),default=2)
    p.add_argument("--arm",choices=ARMS,default="k4")
    p.add_argument("--fold",type=int,choices=range(len(FOLDS)),default=0)
    p.add_argument("--seed",type=int,choices=SEEDS,default=42)
    p.add_argument("--audit",action="store_true")
    a=p.parse_args()
    configure()
    torch.set_num_threads(4)
    if a.audit:
        audit()
        return
    if a.observed is None or a.forecast is None:
        p.error("a physical input and an output NumPy file are required")
    x=torch.as_tensor(np.load(a.observed,allow_pickle=False),dtype=torch.float32,device="cuda")
    assert x.shape==(2,20,32,64)
    m=Issue(a.fold,a.domain,a.arm,a.seed)
    np.save(a.forecast,m(x[None].contiguous(),a.rate)[0].numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
