"""Issue the replicated balanced model and its actual zero-DiPred comparator."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from clean_direct import load
from coverage_data import Banks
from episode_data import Support
from fit_balanced_loss import OUT as FIRST
from fit_balanced_replication import CONFIGS,OUT as FIT,ROOT,SEEDS
from fit_coverage import PURE,STEPS,model_input
from fit_isolated_first import IsolatedState,OUT as ISOLATED
from issue_strong import Context,Issue,UNIT,acquire,device,unpack
from run_innovations import read_json
from train_prefix import configure


def endpoint(arm,seed):
    root,key=FIT,f"{seed}/{arm}"
    if seed==42 and arm=="prior_balanced":
        root,key=FIRST,"prior_final"
    if seed==42 and arm=="prior_plain":
        root,key=ISOLATED,"prior_final/isolated/42/parallel"
    note=read_json(root/"receipt.json")
    folder=root/key
    assert note["fits"][key]==sha_file(folder/"receipt.json")
    fit=read_json(folder/"receipt.json")
    weights=folder/f"step{STEPS[-1]}.pt"
    assert fit["products"][weights.name]==sha_file(weights)
    return weights


class BalancedIssue:
    def __init__(self,arm,seed):
        self.arm=arm
        self.anchor,self.query,_=CONFIGS[arm]
        self.strict_history=self.anchor=="fixed_H"
        self.engine=None if self.strict_history else Issue("strong")
        self.context=Context(history_only=self.strict_history)
        self.proxy=load(PURE)
        self.support=Support()
        self.m=IsolatedState().cuda().eval().requires_grad_(False)
        self.m.load_state_dict(torch.load(endpoint(arm,seed),map_location="cuda",weights_only=True))
        self.steps=[]
        if self.engine is not None:
            self.hook=self.engine.native.net.net.register_forward_pre_hook(lambda _,a:self.steps.append(int(a[1][0])))

    @torch.inference_mode()
    def decode(self,x,point,b,rate):
        time=torch.as_tensor([rate],device=x.device)
        proxy=self.proxy(x,x[:,:,-1:].expand_as(x),time)
        issued=b if self.query=="native" else proxy
        features=model_input(x,point,proxy,issued,time,self.support)
        if self.query=="history":
            assert not features[0][:,-2:].count_nonzero()
        return point+self.m(*features,"parallel")[0]

    @torch.inference_mode()
    def __call__(self,x,rate):
        assert x.shape==(1,2,20,32,64) and x.isfinite().all() and rate in (1,2)
        x=x.contiguous()
        self.steps.clear()
        torch.cuda.synchronize()
        t=perf_counter()
        if self.strict_history:
            assert self.engine is None
            b=None
            memory,_=self.context(x,x,x,benchmarks=False)
            point=memory["center"]
            assert not self.steps
        else:
            b,f,_,calls=acquire(self.engine.native,x)
            assert calls==4 and self.steps==[99,66,33,0]
            v=b+UNIT*unpack(self.engine.direct((f-self.engine.norm["mean"])/self.engine.norm["scale"])[0])
            _,values=self.context(x,b,v,benchmarks=False)
            point=values[self.anchor]
        forecast=self.decode(x,point,b,rate)
        torch.cuda.synchronize()
        self.elapsed=(perf_counter()-t)*1000
        return forecast,b,point


@torch.inference_mode()
def audit():
    meta,raw,refs=Banks().panels["held"]
    observed=raw["x"]
    slots=meta.drop_duplicates(["domain","rate"]).index.to_list()
    rows=[]
    for arm in ("prior_balanced","prior_history_query","history_balanced"):
        issuer=BalancedIssue(arm,42)
        for i in slots:
            row=meta.iloc[i]
            rate=int(row.rate)
            x=observed[i:i+1].cuda()
            b0=refs["native"][i:i+1].cuda()
            a0=refs[issuer.anchor][i:i+1].cuda()
            actual,b,a=issuer(x,rate)
            compare=issuer.decode(x,a0,b0 if issuer.query=="native" else None,rate)
            rows.append(dict(arm=arm,domain=row.domain,file=row.file,rate=rate,steps=" ".join(map(str,issuer.steps)),
                             denoises=len(issuer.steps),elapsed_ms=issuer.elapsed,point_rms_m_s=(a-a0).square().mean().sqrt().item(),
                             forecast_rms_m_s=(actual-compare).square().mean().sqrt().item(),
                             native_rms_m_s=None if b is None else (b-b0).square().mean().sqrt().item()))
    q=pd.DataFrame(rows)
    out=ROOT/"replication_online.csv"
    q.to_csv(out,index=False)
    print(q.to_string(index=False),flush=True)
    assert q.groupby("arm").denoises.nunique().eq(1).all()
    assert q.query("arm=='history_balanced'").denoises.eq(0).all()
    assert q.query("arm!='history_balanced'").denoises.eq(4).all()
    assert q.forecast_rms_m_s.lt(2e-4).all(),q
    write(ROOT/"replication_online.json",dict(code=sha_file(__file__),table=sha_file(out),native_denoises=int(q.denoises.sum()),
          source_fit=sha_file(FIT/"receipt.json"),new_truth_reads_at_issue=0))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed",type=Path,nargs="?")
    p.add_argument("forecast",type=Path,nargs="?")
    p.add_argument("--arm",choices=CONFIGS,default="prior_balanced")
    p.add_argument("--seed",choices=SEEDS,type=int,default=42)
    p.add_argument("--rate",choices=(1,2),type=int,default=1)
    p.add_argument("--audit",action="store_true")
    a=p.parse_args()
    configure()
    device()
    if a.audit:
        audit()
    else:
        if a.observed is None or a.forecast is None:
            p.error("observed and forecast NumPy paths are required")
        x=torch.as_tensor(np.load(a.observed,allow_pickle=False),dtype=torch.float32,device="cuda")
        forecast,_,_=BalancedIssue(a.arm,a.seed)(x[None],a.rate)
        np.save(a.forecast,forecast[0].cpu().numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
