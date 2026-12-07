"""Issue a free residual after the released calibrated motion point, once per observed window."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from calibrated_centers import calibrated_panels
from fit_calibrated_deformation import Head,OUT as FIRST
from fit_calibrated_free import OUT as REPLICATE,ROOT,SEEDS
from fit_coverage import STEPS
from issue_confidence import Issue as MotionIssue
from issue_strong import Context,device
from run_innovations import read_json
from train_prefix import configure

ARMS=("free_field","history_free","strict_free")


class Issue:
    def __init__(self,arm,seed=42):
        self.arm=arm
        self.motion=None if arm=="strict_free" else MotionIssue("fit_clock",42)
        self.h=Context(history_only=True)
        self.b=None
        if self.motion is not None:
            self.original=self.motion.spatial.engine.forecast
            self.motion.spatial.engine.forecast=self.capture
        before=seed==42 and arm=="free_field"
        root,k=(FIRST,arm) if before else (REPLICATE,f"{seed}/{arm}")
        folder=root/k
        note=read_json(folder/"receipt.json")
        assert read_json(root/"receipt.json")["fits"][k]==sha_file(folder/"receipt.json")
        file=folder/f"step{STEPS[-1]}.pt"
        assert note["products"][file.name]==sha_file(file)
        self.m=Head().cuda().eval().requires_grad_(False)
        self.m.load_state_dict(torch.load(file,map_location="cuda",weights_only=True))
        self.calls=[]

    def capture(self,x):
        fields=self.original(x)
        self.b=fields["native"]
        return fields

    @torch.inference_mode()
    def decode(self,x,center,b,h,r):
        native=b if self.arm=="free_field" else h
        d,_=self.m(x,center,native,h,r,"free_field")
        return center+d

    @torch.no_grad()
    def __call__(self,x,rate):
        assert x.shape==(1,2,20,32,64) and x.isfinite().all() and rate in (1,2)
        rx=torch.tensor([rate],device=x.device)
        torch.cuda.synchronize()
        t=perf_counter()
        history=self.h(x,x,x,benchmarks=False)[0]["center"]
        if self.motion is None:
            assert self.b is None
            point=history
            self.calls=[]
        else:
            self.b=None
            with torch.enable_grad():
                point=self.motion(x,rate)
            self.calls=list(self.motion.steps)
            assert self.calls==[99,66,33,0] and self.b is not None
        p=self.decode(x,point,self.b,history,rx)
        torch.cuda.synchronize()
        self.elapsed=1e3*(perf_counter()-t)
        return p,point,history


def audit():
    bank=calibrated_panels()
    reports=[]
    for arm in ("free_field","strict_free"):
        m=Issue(arm,42)
        for role in ("sim_validation","new_forcing"):
            v=bank[role]
            ix=pd.DataFrame(v["rows"]).drop_duplicates("rate").index
            assert len(ix)==2
            for i in ix:
                r=v["rows"][i]
                rate=int(r["rate"])
                x=v["x"][i:i+1].cuda()
                h=v["refs"]["fixed_H"][i:i+1].cuda()
                b=v["refs"]["native"][i:i+1].cuda() if arm=="free_field" else None
                center=h if arm=="strict_free" else v["calibrated"][0,i:i+1].cuda()
                with torch.no_grad():
                    expected=m.decode(x,center,b,h,torch.tensor([rate],device="cuda"))
                    actual,p,reissued_h=m(x,rate)
                rms=[(a-b).square().mean().sqrt().item() for a,b in ((p,center),(actual,expected),(reissued_h,h))]
                reports.append(dict(arm=arm,role=role,file=r["file"],rate=rate,denoises=len(m.calls),elapsed_ms=m.elapsed,
                                    center_rms_m_s=rms[0],forecast_rms_m_s=rms[1],history_rms_m_s=rms[2]))
    q=pd.DataFrame(reports)
    target=ROOT/"free_online.csv"
    q.to_csv(target,index=False)
    print(q.to_string(index=False),flush=True)
    assert q.query("arm=='strict_free'").denoises.eq(0).all()
    assert q.query("arm=='free_field'").denoises.eq(4).all()
    assert q.forecast_rms_m_s.lt(.001).all()
    write(ROOT/"free_online.json",dict(code=sha_file(__file__),fits=sha_file(REPLICATE/"receipt.json"),table=sha_file(target),
          new_native_denoises=int(q.denoises.sum()),reads_future_at_issue=0))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed",type=Path,nargs="?")
    p.add_argument("forecast",type=Path,nargs="?")
    p.add_argument("--arm",choices=ARMS,default="free_field")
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
            p.error("observed and forecast NumPy files are required")
        x=torch.as_tensor(np.load(a.observed,allow_pickle=False),dtype=torch.float32,device="cuda")
        y,*_=Issue(a.arm,a.seed)(x[None],a.rate)
        np.save(a.forecast,y[0].cpu().numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
