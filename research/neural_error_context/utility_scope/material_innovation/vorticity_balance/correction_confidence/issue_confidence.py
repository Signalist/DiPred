"""Issue the frozen motion-state confidence head through one native twenty-frame forecast."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from cf_archive import HERE, read_cache
from confidence_model import input_fields
from cylinder_data import BASE
from episode_data import Support
from fit_confidence import CLOCKS, MODES, OUT, STEPS, clock_apply, process, restore, tag
from fit_cylinder_state import predict
from fit_material import set_device
from issue_cylinder_state import TIMES, frozen_spatial_issue
from kinematics_data import digest
from motion_controls import RESULTS as MOTION, transformed
from projected_phase import short_issues
from cf_archive import canonical, STATES

MODALITIES=("aligned","observed","pure","oof_clock","fit_clock","in_fit")


class Issue:
    def __init__(self, mode, seed=42):
        proof=json.loads((OUT/"receipt.json").read_text())
        assert proof["model"]==digest(HERE/"confidence_model.py")
        seed_claim=proof["models"][str(seed)]
        self.spatial=frozen_spatial_issue("midpoint")
        self.mode=mode
        if mode in MODES:
            self.family,self.evidence,_=MODES[mode]
            self.model=restore(OUT/str(seed),mode,STEPS[-1],seed_claim["heads"][mode])
        else:
            self.family,_=CLOCKS[mode]
            self.evidence=None
            self.model=None
            self.time_weights={int(k):v for k,v in seed_claim["clock"][mode].items()}
        self.state,self.ratio=canonical(self.family,seed)
        self.fixed={int(k):v for k,v in json.loads((MOTION/"receipt.json").read_text())["input_scale"].items()}
        self.helper=Support() if self.family=="support" else None
        self.steps=[]

    def eval_issued(self, partial, index, d):
        if self.model is None:
            p,_=clock_apply(self.time_weights,index,partial[BASE],d)
        else:
            x=input_fields(partial,d,index,self.evidence,self.fixed)
            p,_=process(self.model,x,partial[BASE],d)
        return p

    def __call__(self,x,rate):
        if x.ndim!=5 or tuple(x.shape[1:])!=(2,20,32,64) or not x.isfinite().all():
            raise ValueError("expected finite observations [N,2,20,32,64]")
        if rate not in (1,2):
            raise ValueError("rate must match registered cadence 1 or 2")
        x=x.contiguous()
        known=self.spatial.engine.forecast(x)
        self.steps=list(self.spatial.engine.steps)
        assert self.steps==TIMES
        index=pd.DataFrame(dict(rate=[rate]*len(x),dx=self.spatial.dx,dy=self.spatial.dy,dt=.02*rate))
        center=self.spatial.predict(x,known["midpoint"],index,known["native"])
        bank=dict(x=x,native=known["native"],**{BASE:center})
        if self.family=="support":
            bank["hindcast"]=short_issues(x,self.helper)
            issued=predict(self.state,bank,index,STATES[self.family])
        else:
            issued=predict(self.state,transformed(bank,index,"motion_only",self.ratio),index,STATES[self.family])
        return self.eval_issued(bank,index,issued-center)


def audit():
    _,bank,index,pending=next(t for t in read_cache() if t[0]=="registered_replay")
    report=[]
    for mode in MODALITIES:
        engine=Issue(mode)
        for rate,part in index.groupby("rate"):
            for i in part.index[~part.file.duplicated()][:2]:
                fields={k:v[i:i+1] for k,v in bank.items() if k!="y"}
                d=pending[tag(engine.family,42,False)][i:i+1]
                expected=engine.eval_issued(fields,index.iloc[i:i+1],d)
                torch.cuda.synchronize()
                t=perf_counter()
                actual=engine(fields["x"],int(rate))
                torch.cuda.synchronize()
                ms=(perf_counter()-t)*1_000
                e=actual-expected
                a=e.abs().max().item()
                b=e.square().mean().sqrt().item()
                assert a<.006 and b<.001 and engine.steps==TIMES and actual.isfinite().all()
                report.append(dict(arm=mode,rate=rate,file=index.file.iloc[i],origin=index.origin.iloc[i],
                                   max_field_diff=a,rms_field_diff=b,serial_ms=ms,denoise_calls=4,labels=engine.steps,
                                   short_hindcasts=engine.helper is not None))
    pd.DataFrame(report).to_csv(OUT/"online.csv",index=False)
    stamp=dict(code=digest(Path(__file__)),training=digest(OUT/"receipt.json"),issues=len(report),
               independent_confirmation_opened=0)
    (OUT/"online_receipt.json").write_text(json.dumps(stamp,indent=2)+"\n")
    print("Observed-only inference verified on",len(report),"single-trajectory forecast/arm pairs",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("observation",nargs="?",type=Path)
    p.add_argument("forecast",nargs="?",type=Path)
    p.add_argument("--rate",type=int,choices=(1,2))
    p.add_argument("--arm",choices=MODALITIES,default="aligned")
    p.add_argument("--audit",action="store_true")
    a=p.parse_args()
    set_device()
    if a.audit:
        audit()
    else:
        if not all((a.observation,a.forecast,a.rate)):
            p.error("supply two NumPy files and --rate, or run --audit")
        x=torch.as_tensor(np.load(a.observation,allow_pickle=False),device="cuda",dtype=torch.float32)
        single=x.ndim==4
        y=Issue(a.arm)(x[None] if single else x,a.rate).detach().cpu().numpy()
        np.save(a.forecast,y[0] if single else y)
