"""Issue the frozen orthogonal residual using one native trajectory and observed support."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from build_issue import HERE,load,short_forecasts
from cylinder_data import HISTORY
from fit_confidence import clock_apply
from fit_cylinder_state import predict,restore
from fit_material import set_device
from hindcast_model import query,support
from history_basis import native_defaults
from innovation_fields import InnovationReadout
from issue_cylinder_state import TIMES,frozen_spatial_issue
from issue_innovations import Issue as NativeAnchor,checkpoint as native_head,estimate
from kinematics_data import digest
from motion_controls import SEEDS
from motion_query import RESULTS as QUERY,legal_bank
from projected_phase import short_issues
from run_factorial import OUT as FACTORIAL,WEIGHTS
from run_hindcast import OUT
from run_innovations import read_json,write
from train_span import OUT as SPAN,SpanHead

MODES=("signed","observed","direct")


def pinned_head(folder,kind):
    r=read_json(folder/"receipt.json")
    path=folder/"step600.pt"
    assert digest(path)==r["products"][path.name]
    m=kind().cuda().eval()
    m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return m


class Issue:
    def __init__(self,seed):
        self.native=NativeAnchor(seed)
        self.native_head=native_head(seed,"history",full_fit=True)
        prior=FACTORIAL/str(seed)
        self.history=frozen_spatial_issue("history_endpoint")
        self.history_head=pinned_head(prior/"strict_history"/"history",InnovationReadout)
        record=read_json(WEIGHTS)["models"]["motion_zero_native"][str(seed)]
        self.history_state=restore("history_only",600,QUERY/"motion_zero_native"/str(seed),
                                   {"heads":{"history_only":record}})
        self.history_clock={int(k):p for k,p in read_json(prior/"lock.json")["strict_clock"].items()}
        selected=SPAN/str(seed)
        self.heads={mode:pinned_head(selected/mode,SpanHead) for mode in MODES}
        self.blend={int(k):v for k,v in read_json(OUT/str(seed)/"lock.json")["coefficients"].items()}

    def prepare(self,x,rate):
        if x.ndim!=5 or tuple(x.shape[1:])!=(2,20,32,64) or not x.isfinite().all():
            raise ValueError("expected finite [B,2,20,32,64] observed velocities")
        native_defaults()
        frozen,b,h,s=self.native.prepare(x,rate,history_messages=True)
        assert self.native.steps==TIMES
        a=estimate(self.native_head,x,frozen,b,h,s,rate,"history")
        # The strict anchor is computed from X by its independent history engine.
        history_endpoint=self.history.engine.run(x)
        assert self.history.engine.steps==[]
        idx=pd.DataFrame(dict(rate=[rate]*len(x),dt=.02*rate,dx=self.history.dx,dy=self.history.dy))
        spatial=self.history.predict(x,history_endpoint,idx)
        history_input=dict(x=x,hindcast=short_issues(x,self.native.old.helper),history_endpoint=history_endpoint,
                           **{HISTORY:spatial})
        raw=predict(self.history_state,legal_bank(history_input,idx,"motion_zero_native"),idx,"history_only")
        v,_=clock_apply(self.history_clock,idx,spatial,raw-spatial)
        h=estimate(self.history_head,x,v,spatial,history_endpoint,spatial,rate,"history")
        return a,h,b

    @torch.inference_mode()
    def readout(self,x,a,h,b,rate,mode):
        r=x.new_full((len(x),),rate)
        features=query(x,a,h,b,r)
        past=short_forecasts(x,self.native.old.helper).cuda()
        tokens,_=support(x,past,r)
        key="observed" if mode=="direct" else mode
        span=h-a
        anchor=a+a.new_tensor(self.blend[rate])[None,None,:,None,None]*span
        point,_=self.heads[mode](features,tokens[key],anchor,span,mode)
        return point

    def __call__(self,x,rate,mode):
        return self.readout(x,*self.prepare(x,rate),rate,mode)


def audit(seed):
    engine=Issue(seed)
    archive,t=load("registered_replay",past_only=True)
    saved=archive["anchors"][seed]
    proof=[]
    for rate,tab in t.groupby("rate"):
        for i in tab.index[~tab.file.duplicated()][:2]:
            x=archive["x"][i:i+1].cuda().contiguous()
            n=archive["references"]["native"][i:i+1].cuda()
            a,h=(saved[k][i:i+1].cuda() for k in ("A","H"))
            torch.cuda.synchronize()
            start=perf_counter()
            shared=engine.prepare(x,int(rate))
            torch.cuda.synchronize()
            main=(perf_counter()-start)*1000
            for mode in MODES:
                expected=engine.readout(x,a,h,n,int(rate),mode)
                torch.cuda.synchronize()
                begin=perf_counter()
                actual=engine.readout(x,*shared,int(rate),mode)
                torch.cuda.synchronize()
                extra=(perf_counter()-begin)*1000
                drift=actual-expected
                abs_max=drift.abs().max().item()
                rms=drift.square().mean().sqrt().item()
                assert rms<.001 and abs_max<.006
                proof.append(dict(mode=mode,file=t.file.iloc[i],rate=rate,boundary=t.boundary.iloc[i],
                    shared_issue_ms=main,residual_ms=extra,max_abs_diff=abs_max,rms_diff=rms,
                    native_steps=engine.native.steps,strict_steps=engine.history.engine.steps))
    out=HERE/"online.csv"
    pd.DataFrame(proof).to_csv(out,index=False)
    write(HERE/"online_receipt.json",dict(code=digest(Path(__file__)),checked_heads=digest(SPAN/str(seed)/"receipt.json"),
          upstream_observed_archive=digest(HERE/"archive.json"),audit=digest(out),comparisons=len(proof),
          native_windows=len(proof)//len(MODES),native_denoises=4*len(proof)//len(MODES),
          independent_confirmation_opened=0))
    print("Verified",len(proof),"observed-only forecasts with one native trajectory per window",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("observation",type=Path,nargs="?")
    p.add_argument("output",type=Path,nargs="?")
    p.add_argument("--rate",type=int,choices=(1,2))
    p.add_argument("--mode",choices=MODES,default="observed")
    p.add_argument("--seed",type=int,choices=SEEDS,default=42)
    p.add_argument("--audit",action="store_true")
    a=p.parse_args()
    set_device()
    if a.audit:
        audit(a.seed)
    else:
        if not (a.observation and a.output and a.rate):
            p.error("provide physical 20-frame observations, output, and registered sampling factor")
        x=torch.as_tensor(np.load(a.observation,allow_pickle=False),device="cuda",dtype=torch.float32)
        single=x.ndim==4
        if single:
            x=x[None]
        pred=Issue(a.seed)(x.contiguous(),a.rate,a.mode).cpu().numpy()
        np.save(a.output,pred[0] if single else pred)
