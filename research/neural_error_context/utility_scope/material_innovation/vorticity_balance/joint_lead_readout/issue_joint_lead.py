"""Run one new corrector on the frozen wide point without extra denoising."""

import argparse
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from build_issue import aux_full, load, short_forecasts
from issue_cylinder_state import TIMES
from issue_hindcast import Issue as FrozenIssue
from issue_lead_transition import Issue as PriorIssue
from joint_lead_model import ARMS
from kinematics_data import digest
from motion_controls import SEEDS
from objective_joint_lead import ARMS as BOUNDARY, OUT as BOUNDARY_DIR, restore as restore_boundary
from run_innovations import write
from train_joint_lead import HERE, OUT, restore
from train_lead_transition import Issued
from train_prefix import configure


class Issue(PriorIssue):
    def __init__(self,seed=42,method="free_boundary"):
        super_arm=method[:-9] if method.endswith("_boundary") else method
        boundary=method.endswith("_boundary")
        if super_arm not in (BOUNDARY if boundary else ARMS):
            raise ValueError(f"unknown joint corrector {method}")
        self.arm=super_arm
        self.upstream=FrozenIssue(seed)
        self.bundle=Issued(seed)
        self.model=(restore_boundary if boundary else restore)(seed,(super_arm,))[super_arm]

    @torch.inference_mode()
    def readout(self,x,a,h,b,rate,past=None,aux=None):
        helper=self.upstream.native.old.helper
        if past is None:
            past=short_forecasts(x,helper).cuda()
        if aux is None:
            aux=aux_full(x,helper).cuda()
        values=self.bundle.readout(x,a,h,b,aux,x.new_full((len(x),),rate),past)
        return self.model(values["proxy"],values["tokens"],values["base"],values["history"],self.arm)[0]


def audit(seed,method):
    m=Issue(seed,method)
    obs,idx=load("registered_replay",past_only=True)
    reports=[]
    for rate,t in idx.groupby("rate"):
        for j in t.index[~t.file.duplicated()][:2]:
            i=slice(j,j+1)
            x=obs["x"][i].cuda().contiguous()
            a,h=(obs["anchors"][seed][k][i].cuda() for k in ("A","H"))
            b=obs["references"]["native"][i].cuda()
            past=obs["past_issues"][i].cuda()
            aux=obs["auxiliary"][i].cuda()
            forecast=m.readout(x,a,h,b,int(rate),past,aux)
            m.readout(x.flip(-1),a,h,b,int(rate),past,aux)
            assert torch.equal(forecast,m.readout(x,a,h,b,int(rate),past,aux))
            torch.cuda.synchronize()
            start=perf_counter()
            with torch.inference_mode():
                online=m(x,int(rate))
            torch.cuda.synchronize()
            elapsed=1000*(perf_counter()-start)
            steps=m.upstream.native.steps
            assert steps==TIMES and m.upstream.history.engine.steps==[]
            err=online-forecast
            rms=err.square().mean().sqrt().item()
            assert rms<.001 and err.abs().max().item()<.006
            reports.append(dict(arm=method,rate=rate,file=idx.file.iloc[j],origin=idx.origin.iloc[j],
                                elapsed_ms=elapsed,rms=rms,max_abs_diff=err.abs().max().item(),
                                native_steps=steps))
    table=pd.DataFrame(reports)
    path=HERE/f"online_{method}.csv"
    table.to_csv(path,index=False)
    folder=BOUNDARY_DIR if method.endswith("_boundary") else OUT
    write(HERE/f"online_{method}_receipt.json",dict(code=digest(Path(__file__)),
          freeze=digest(folder/str(seed)/"freeze.json"),csv=digest(path),windows=len(table),
          native_denoises=4*len(table),independent_confirmation_opened=0,window_reset=True))
    print(table[["elapsed_ms","rms"]].median().to_string(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=SEEDS,default=42)
    p.add_argument("--method",choices=(*ARMS,*(k+"_boundary" for k in BOUNDARY)),default="free_boundary")
    args=p.parse_args()
    configure()
    audit(args.seed,args.method)
