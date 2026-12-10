"""Issue a frozen archive reference plus one learned state head from an observed 20-frame window."""
import argparse
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from clean_direct import load
from coverage_data import Banks
from episode_data import Support
from fit_coverage import PURE,STEPS,model_input
from fit_isolated_first import IsolatedState,OUT as ISOLATED,SPEC as ISOLATED_SPEC
from fit_strong_anchor import ANCHOR,OUT as STRONG,SPEC as STRONG_SPEC
from prepare_coverage import CAD,ROOT
from rotating_model import RotatingState
from run_innovations import read_json
from train_prefix import configure

sys.path.insert(0,str(CAD))
from cadence_data import Context,Issue,UNIT,acquire,device,unpack

CONFIGS={"logit_k4":(ANCHOR,"k4",RotatingState,STRONG,STRONG_SPEC,"broad/k4"),
         "logit_parallel":(ANCHOR,"parallel",RotatingState,STRONG,STRONG_SPEC,"broad/parallel"),
         "logit_isolated":(ANCHOR,"parallel",IsolatedState,ISOLATED,ISOLATED_SPEC,"ordinary_logit/isolated/42/parallel"),
         "prior_parallel":("prior_final","parallel",RotatingState,ISOLATED,ISOLATED_SPEC,"prior_final/regular/42/parallel"),
         "prior_isolated":("prior_final","parallel",IsolatedState,ISOLATED,ISOLATED_SPEC,"prior_final/isolated/42/parallel")}


class StrongIssue:
    def __init__(self,name):
        self.name=name
        self.anchor,self.arm,ctype,root,spec,key=CONFIGS[name]
        r=read_json(root/"receipt.json")
        assert r["definition"]==sha_file(spec) and r["fits"][key]==sha_file(root/key/"receipt.json")
        folder=root/key
        note=read_json(folder/"receipt.json")
        weights=folder/f"step{STEPS[-1]}.pt"
        assert sha_file(weights)==note["products"][weights.name]
        self.model=ctype().cuda().eval().requires_grad_(False)
        self.model.load_state_dict(torch.load(weights,map_location="cuda",weights_only=True))
        self.native=Issue("strong")
        self.context=Context()
        self.proxy=load(PURE)
        self.support=Support()

    @torch.inference_mode()
    def correct(self,x,b,base,rate):
        time=torch.full((len(x),),rate,device=x.device)
        persistence=x[:,:,-1:].expand_as(x)
        proxy=self.proxy(x,persistence,time)
        q=model_input(x,base,proxy,b,time,self.support)
        return base+self.model(*q,self.arm)[0]

    @torch.inference_mode()
    def __call__(self,x,rate):
        assert x.shape==(1,2,20,32,64) and x.isfinite().all() and rate in (1,2)
        x=x.contiguous()
        torch.cuda.synchronize()
        t=perf_counter()
        b,f,_,self.calls=acquire(self.native.native,x)
        assert self.calls==4
        v=b+UNIT*unpack(self.native.direct((f-self.native.norm["mean"])/self.native.norm["scale"])[0])
        _,values=self.context(x,b,v,benchmarks=self.anchor==ANCHOR)
        base=values[self.anchor]
        output=self.correct(x,b,base,rate)
        torch.cuda.synchronize()
        self.elapsed_ms=(perf_counter()-t)*1000
        return output,b,base


@torch.inference_mode()
def audit():
    meta,raw,refs=Banks().panels["held"]
    examples=[meta[meta.domain.eq("source")].index[0]]
    numeric=meta.index[meta.domain.eq("numerical_controlled_cylinder")]
    examples+= [next(j for j in numeric if meta.loc[j,"rate"]==rate) for rate in (1,2)]
    rows=[]
    for name in ("logit_k4","prior_isolated"):
        m=StrongIssue(name)
        for j in examples:
            info=meta.iloc[j]
            x=raw["x"][j:j+1].cuda()
            b0=refs["native"][j:j+1].cuda()
            anchor0=refs[m.anchor][j:j+1].cuda()
            cached=m.correct(x,b0,anchor0,int(info.rate))
            out,b,a=m(x,int(info.rate))
            delta=[(left-right).square().mean().sqrt().item() for left,right in ((b,b0),(a,anchor0),(out,cached))]
            rows.append(dict(method=name,domain=info.domain,file=info.file,rate=int(info.rate),denoises=m.calls,
                            elapsed_ms=m.elapsed_ms,native_rms_m_s=delta[0],point_rms_m_s=delta[1],forecast_rms_m_s=delta[2]))
    q=pd.DataFrame(rows)
    f=ROOT/"strong_online.csv"
    q.to_csv(f,index=False)
    print(q.to_string(index=False),flush=True)
    assert q.denoises.eq(4).all() and q.native_rms_m_s.lt(8e-5).all(),q
    assert q.forecast_rms_m_s.lt(2e-4).all(),q
    write(ROOT/"strong_online.json",dict(code=sha_file(__file__),table=sha_file(f),new_native_denoises=int(q.denoises.sum()),
          fit=sha_file(STRONG/"receipt.json"),isolated_fit=sha_file(ISOLATED/"receipt.json"),target_reads_in_issuer=0))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed",type=Path,nargs="?")
    p.add_argument("forecast",type=Path,nargs="?")
    p.add_argument("--arm",choices=CONFIGS,default="logit_k4")
    p.add_argument("--rate",type=int,choices=(1,2),default=1)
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
        out,_,_=StrongIssue(a.arm)(x[None],a.rate)
        np.save(a.forecast,out[0].cpu().numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
