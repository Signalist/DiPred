"""Issue an observed-only innovation correction from the shared Native trajectory."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from cf_archive import read_cache, STATES
from cylinder_data import BASE, HISTORY
from fit_cylinder_state import predict
from fit_material import set_device
from innovation_fields import InnovationReadout, current_fields, message_fields
from issue_confidence import Issue as FrozenMotion
from issue_cylinder_state import TIMES, frozen_spatial_issue
from kinematics_data import digest
from projected_phase import short_issues
from run_innovations import HERE,RUNS,STEPS,frozen_point,read_json,write

MODES = ("aligned","current","history")


def checkpoint(seed, arm, full_fit=False):
    root=RUNS/(f"in_fit_{seed}" if full_fit else str(seed))
    record=read_json(root/"receipt.json")
    local=root/arm
    assert digest(local/"receipt.json")==record["arms"][arm]
    weight=f"step{STEPS[-1]}.pt"
    assert digest(local/weight)==read_json(local/"receipt.json")["products"][weight]
    model=InnovationReadout().cuda().eval()
    model.load_state_dict(torch.load(local/weight,map_location="cpu",weights_only=True))
    return model


@torch.inference_mode()
def estimate(model, x, center, native, h, spatial, rate, arm):
    r = x.new_full((len(x),),rate)
    placeholder = torch.zeros(len(x),dtype=torch.long,device=x.device)
    level = current_fields(x,center,native,h,r)
    messages,mask = message_fields(native,center,h,spatial,r,placeholder,arm)
    jump,_=model(level,messages,mask,r)
    return center+jump


class Issue:
    def __init__(self, seed=42):
        self.old = FrozenMotion("fit_clock",seed)
        self.spatial_history = frozen_spatial_issue("history_endpoint")
        self.steps = []

    def prepare(self, x, rate, history_messages=False):
        if x.ndim!=5 or tuple(x.shape[1:])!=(2,20,32,64) or not x.isfinite().all():
            raise ValueError("expected finite input [N,2,20,32,64]")
        if rate not in (1,2):
            raise ValueError("expected a registered physical cadence factor of 1 or 2")
        x=x.contiguous()
        known=self.old.spatial.engine.forecast(x)
        self.steps=list(self.old.spatial.engine.steps)
        assert self.steps==TIMES
        table=pd.DataFrame(dict(rate=[rate]*len(x),dt=.02*rate,dx=self.old.spatial.dx,dy=self.old.spatial.dy))
        native,h = known["native"],known["history_endpoint"]
        center=self.old.spatial.predict(x,known["midpoint"],table,native)
        bank=dict(x=x,native=native,hindcast=short_issues(x,self.old.helper),**{BASE:center})
        prior=predict(self.old.state,bank,table,STATES["support"])
        frozen=self.old.eval_issued(bank,table,prior-center)
        spatial=self.spatial_history.predict(x,h,table) if history_messages else h
        return frozen,native,h,spatial


def audit(seed):
    tool=Issue(seed)
    models={(label,arm):checkpoint(seed,arm,label=="full_fit")
            for label in ("out_of_fold","full_fit") for arm in MODES}
    _,data,index,cache=next(a for a in read_cache() if a[0]=="registered_replay")
    known=frozen_point(data,index,cache,seed,False)
    proof=[]
    for rate,group in index.groupby("rate"):
        for i in group.index[~group.file.duplicated()][:2]:
            x=data["x"][i:i+1]
            on_archive=(known[i:i+1],data["native"][i:i+1],data["history_endpoint"][i:i+1],data[HISTORY][i:i+1])
            torch.cuda.synchronize()
            start=perf_counter()
            shared=tool.prepare(x,int(rate),True)
            torch.cuda.synchronize()
            main=(perf_counter()-start)*1000
            for (fit_base,mode),model in models.items():
                expected=estimate(model,x,*on_archive,int(rate),mode)
                torch.cuda.synchronize()
                start=perf_counter()
                actual=estimate(model,x,*shared,int(rate),mode)
                torch.cuda.synchronize()
                spent=(perf_counter()-start)*1000
                delta=expected-actual
                worst=delta.abs().max().item()
                rms=delta.square().mean().sqrt().item()
                assert worst<.006 and rms<.001
                proof.append(dict(fit_base=fit_base,arm=mode,rate=int(rate),file=index.file.iloc[i],boundary=index.boundary.iloc[i],
                                  shared_issue_ms=main,readout_ms=spent,max_abs_drift=worst,rms_drift=rms,
                                  native_steps=tool.steps))
    out=HERE/"online.csv"
    pd.DataFrame(proof).to_csv(out,index=False)
    write(HERE/"online_receipt.json",dict(code=digest(Path(__file__)),audit=digest(out),
          trained={k:digest(RUNS/k/"receipt.json") for k in (str(seed),f"in_fit_{seed}")},
          comparisons=len(proof),issued_windows=len(proof)//len(models),
          native_denoises=4*len(proof)//len(models),independent_confirmation_opened=0))
    print("Verified",len(proof),"matched online/archival fields",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("observations",type=Path,nargs="?")
    cli.add_argument("prediction",type=Path,nargs="?")
    cli.add_argument("--rate",type=int,choices=(1,2))
    cli.add_argument("--arm",choices=MODES,default="aligned")
    cli.add_argument("--seed",type=int,default=42)
    cli.add_argument("--full-fit-exposure",action="store_true")
    cli.add_argument("--audit",action="store_true")
    a=cli.parse_args()
    set_device()
    if a.audit:
        audit(a.seed)
    else:
        if not (a.observations and a.prediction and a.rate):
            cli.error("supply observed physical velocity, output, and registered rate")
        x=torch.as_tensor(np.load(a.observations,allow_pickle=False),dtype=torch.float32,device="cuda")
        single=x.ndim==4
        if single:
            x=x[None]
        inputs=Issue(a.seed).prepare(x,a.rate,a.arm=="history")
        fitted=estimate(checkpoint(a.seed,a.arm,a.full_fit_exposure),x,*inputs,a.rate,a.arm).cpu().numpy()
        np.save(a.prediction,fitted[0] if single else fitted)
