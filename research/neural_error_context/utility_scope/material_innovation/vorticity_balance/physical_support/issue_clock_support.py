"""Issue the physical-support neural corrector with one native DiPred trajectory."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from condition_issue import Native,STEPS as NATIVE_STEPS,directions,native_defaults,native_map
from fit_clock_support import OUT,ROOT,SEED,STEPS,predict
from issue_centres import CHOICES, load_centres, means, observed
from issue_history_response import PureHistory
from kinematics_data import physical
from physical_inputs import support
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from scale_screen import feature_views
from train_prefix import configure


class Issue:
    def __init__(self,fold,domain,native):
        self.h=PureHistory(fold)
        self.domain=domain
        self.main=Native() if native else None
        self.steps=[]
        self.arm="physical" if native else "zero_native"
        self.weights=OUT/"screen"/f"{fold}_{SEED}_{self.arm}"
        proof=read_json(OUT/"screen"/"receipt.json")
        assert proof["fits"][self.weights.name]==sha_file(self.weights/"receipt.json")
        if self.main is not None:
            self.hook=self.main.net.net.register_forward_pre_hook(lambda _,a:self.steps.append(int(a[1][0])))

    @torch.no_grad()
    def read(self,x,h,p,b,base,rate):
        r=torch.full((len(x),),rate,device=x.device)
        query=feature_views(x,h,p,b,r)["raw" if self.main is not None else "zero_native"]
        k,e,_,clock=support(x,r,self.h.path.helper,True)
        return base.cpu()+predict((query,k,e,clock,r),self.weights,STEPS[-1])

    @torch.no_grad()
    def __call__(self,x,rate):
        assert x.shape[1:]==(2,20,32,64) and rate in (1,2) and x.isfinite().all()
        native_defaults()
        torch.cuda.synchronize()
        now=perf_counter()
        p=torch.stack([m(x,rate) for m in self.h.path.strict]).mean(0)
        assert self.h.path.native is None and self.h.path.center.issue.native is None
        assert all(not model.source.spatial.engine.steps for model in self.h.path.strict)
        self.steps.clear()
        if self.main is None:
            b=p
        else:
            u=(x-self.main.mean)/self.main.std
            b=native_map(self.main,u,torch.zeros_like(u))
            assert self.steps==list(NATIVE_STEPS)
        if self.domain=="measured":
            upstream=physical(self.h.path.center(x)[0])
            h=self.h.point(x,upstream,p,rate)
            delta=self.h.secant(x,rate,directions(x,self.h.path.helper)["aligned"])
            values=means((x,b,[{"rate":rate} for _ in x]),h,p,upstream,delta,self.h.fold,self.h.path.helper)
            base=h+values[0 if self.main is not None else 1]
        else:
            h=base=p
        answer=self.read(x,h,p,b,base,rate)
        torch.cuda.synchronize()
        self.elapsed=(perf_counter()-now)*1000
        return answer


@torch.no_grad()
def audit():
    audited=[]
    for domain in CHOICES:
        packet,_=observed(domain)
        centres=load_centres(domain)
        assert packet["rows"]==centres["rows"]
        _,held=fold_arrays(packet["rows"],FOLDS[0])
        for native in (True,False):
            m=Issue(0,domain,native)
            for rate in (1,2):
                i=next(j for j in held if packet["rows"][j]["rate"]==rate)
                k=slice(i,i+1)
                x=packet["x"][k].cuda().contiguous()
                p=torch.stack([v["strict_full"][k] for v in packet["pred"].values()]).mean(0).cuda()
                b=packet["shared"]["native"][k].cuda() if native else p
                if domain=="measured":
                    h=centres["anchor"][k].cuda()
                    base=h+centres["mean_native" if native else "mean_history"][k].cuda()
                else:
                    h=base=p
                actual=m(x,rate)
                archival=m.read(x,h,p,b,base,rate)
                diff=(actual-archival).abs()
                audited.append(dict(domain=domain,rate=rate,arm=m.arm,file=packet["rows"][i]["file"],denoises=len(m.steps),
                                    history_cases=3 if domain=="measured" else 1,elapsed_ms=m.elapsed,
                                    rmse=diff.square().mean().sqrt().item(),peak=diff.max().item()))
    result=pd.DataFrame(audited)
    assert len(result)==8 and sorted(result.denoises.tolist())==[0]*4+[4]*4 and result.rmse.lt(8e-5).all(),result
    out=ROOT/"online.csv"
    result.to_csv(out,index=False)
    write(ROOT/"online.json",dict(code=sha_file(__file__),fits=sha_file(OUT/"screen"/"receipt.json"),table=sha_file(out),
          targets_read=0,added_denoises=int(result.denoises.sum()),history_cases=int(result.history_cases.sum())))
    print(result.to_string(index=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed",type=Path,nargs="?")
    p.add_argument("predicted",type=Path,nargs="?")
    p.add_argument("--modality",choices=CHOICES,default="measured")
    p.add_argument("--fold",type=int,choices=range(len(FOLDS)),default=0)
    p.add_argument("--rate",type=int,choices=(1,2),default=2)
    p.add_argument("--zero-native",action="store_true")
    p.add_argument("--audit",action="store_true")
    a=p.parse_args()
    configure()
    torch.set_num_threads(4)
    if a.audit:
        audit()
        return
    if a.observed is None or a.predicted is None:
        p.error("both observed and predicted file paths are required")
    x=torch.as_tensor(np.load(a.observed,allow_pickle=False),device="cuda",dtype=torch.float32)
    assert x.shape==(2,20,32,64)
    answer=Issue(a.fold,a.modality,not a.zero_native)(x.unsqueeze(0).contiguous(),a.rate)[0]
    np.save(a.predicted,answer.numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
