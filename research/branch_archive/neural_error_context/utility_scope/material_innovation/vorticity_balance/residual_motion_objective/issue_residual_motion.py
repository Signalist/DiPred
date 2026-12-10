"""Deploy the lag-trained or full-band corrector on one Native trajectory."""

import argparse
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from build_issue import aux_full, load, short_forecasts
from issue_cylinder_state import TIMES
from issue_hindcast import Issue as FrozenIssue
from issue_lead_transition import Issue as PriorIssue
from kinematics_data import digest
from motion_controls import SEEDS
from run_innovations import write
from train_lead_transition import Issued
from train_prefix import configure
import train_residual_motion as lag
import train_spatial_band_motion as band


class Issue(PriorIssue):
    def __init__(self,seed=42,method="full"):
        if method not in (*lag.ARMS,*band.ARMS):
            raise ValueError(f"unknown residual motion method {method}")
        self.upstream=FrozenIssue(seed)
        self.bundle=Issued(seed)
        self.arm=method
        self.band=method in band.ARMS
        self.model=(band if self.band else lag).restore(seed,(method,))[method]

    @torch.inference_mode()
    def readout(self,x,a,h,b,rate,past=None,aux=None):
        helper=self.upstream.native.old.helper
        if past is None:
            past=short_forecasts(x,helper).cuda()
        if aux is None:
            aux=aux_full(x,helper).cuda()
        values=self.bundle.readout(x,a,h,b,aux,x.new_full((len(x),),rate),past)
        q,t,v,d=[values[k] for k in ("proxy","tokens","base","history")]
        if self.band:
            common,native,history=band.edge_features(v,b,h,x)
            detail=history if self.arm=="full_proxy" else native
            if self.arm=="full_shift":
                detail=detail.roll(11,dims=-1)
            return self.model(torch.cat((q,common,detail),1),t,v,d,self.arm)[0]
        return self.model(q,t,v,d,"free")[0]


def audit(seed,method):
    m=Issue(seed,method)
    obs,idx=load("registered_replay",past_only=True)
    log=[]
    for rate,v in idx.groupby("rate"):
        for j in v.index[~v.file.duplicated()][:2]:
            i=slice(j,j+1)
            x=obs["x"][i].cuda().contiguous()
            a,h=(obs["anchors"][seed][k][i].cuda() for k in ("A","H"))
            b=obs["references"]["native"][i].cuda()
            aux=obs["auxiliary"][i].cuda()
            past=obs["past_issues"][i].cuda()
            cached=m.readout(x,a,h,b,int(rate),past,aux)
            m.readout(x.flip(-1),a,h,b,int(rate),past,aux)
            assert torch.equal(cached,m.readout(x,a,h,b,int(rate),past,aux))
            torch.cuda.synchronize()
            started=perf_counter()
            with torch.inference_mode():
                issued=m(x,int(rate))
            torch.cuda.synchronize()
            elapsed=1000*(perf_counter()-started)
            assert m.upstream.native.steps==TIMES and m.upstream.history.engine.steps==[]
            d=issued-cached
            rms=d.square().mean().sqrt().item()
            assert rms<.001 and d.abs().max().item()<.006
            log.append(dict(method=method,file=idx.file.iloc[j],origin=idx.origin.iloc[j],rate=rate,
                            lat_ms=elapsed,rms=rms,max_abs_diff=d.abs().max().item(),native_steps=TIMES))
    table=pd.DataFrame(log)
    p=lag.HERE/f"online_{method}.csv"
    table.to_csv(p,index=False)
    chosen=band.OUT if m.band else lag.OUT
    write(lag.HERE/f"online_{method}_receipt.json",dict(code=digest(Path(__file__)),csv=digest(p),
          freeze=digest(chosen/str(seed)/"freeze.json"),windows=len(table),native_denoises=len(table)*4,
          independent_confirmation_opened=0,window_reset=True))
    print(table[["lat_ms","rms"]].median().to_string(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=SEEDS,default=42)
    p.add_argument("--method",choices=(*lag.ARMS,*band.ARMS),default="full")
    settings=p.parse_args()
    configure()
    audit(settings.seed,settings.method)
