"""Run a frozen local-hindcast corrector using only one observed window."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from episode_data import Support
from history_basis import XOnlyCenter, native_defaults
from kinematics_data import physical
from load_signal import ROOT
from matched_modality import paths, validate
from observed_attention import ARMS, LOCK, STEPS, checkpoint, condition, pred, support_fields
from revision_data import ReferenceIssue
from ridge_data import FOLDS
from run_innovations import read_json
from scale_screen import feature_views, frozen_center, restore
from strict_motion_band import StrictIssue
from train_prefix import configure
from train_ridge import SEEDS


class Forecast:
    def __init__(self, arm, fold, seed):
        assert arm in ARMS and fold in range(len(FOLDS))
        self.arm, self.fold, self.seed=arm,fold,seed
        self.previous=read_json(LOCK)["source"]["old_history_weights"]
        self.center=XOnlyCenter()
        self.strict=[StrictIssue(seed=s) for s in SEEDS]
        self.helper=Support()
        self.native=None if arm=="zero_native" else ReferenceIssue()
        self.denoises=0

    @torch.no_grad()
    def features(self,x,history,proxy,native,rate):
        interval=torch.full((len(x),),rate,device=x.device)
        center=frozen_center(x,history,proxy,proxy,interval,self.fold,42,self.previous)
        state=restore(42,self.fold,"zero_native",320)
        center=center+state(feature_views(x,history,proxy,proxy,interval)["zero_native"])
        key="zero_native" if self.arm=="zero_native" else "raw"
        query=feature_views(x,center,proxy,native,interval)[key]
        support=support_fields(x,self.helper)
        return center,condition(query,*support,self.arm)

    @torch.no_grad()
    def read(self,x,h,p,b,rate):
        center,z=self.features(x,h,p,b,rate)
        return pred(z,center,checkpoint(self.seed,self.fold,self.arm),STEPS[-1])

    @torch.no_grad()
    def __call__(self, x, rate):
        assert x.shape[1:]==(2,20,32,64) and x.isfinite().all() and rate in (1,2)
        native_defaults()
        history=physical(self.center(x)[0])
        proxy=torch.stack([m(x,rate) for m in self.strict]).mean(0)
        assert self.center.issue.native is None and all(not m.source.spatial.engine.steps for m in self.strict)
        if self.native is None:
            b=proxy
            self.denoises=0
        else:
            b=self.native(x)["native"]
            self.denoises=self.native.denoises
            assert self.denoises==len(x)*4
        return self.read(x,history,proxy,b,rate)


def audit():
    source,_=paths()
    validate(source)
    archive=torch.load(source,map_location="cpu",weights_only=False)
    meta=pd.DataFrame(archive["rows"])
    report=[]
    for arm in ("signed","zero_native"):
        selected=meta[meta.group.astype(int).isin(FOLDS[0])].drop_duplicates("rate")
        assert len(selected)==2
        model=Forecast(arm,0,42)
        for j,row in selected.iterrows():
            idx=slice(j,j+1)
            x=archive["x"][idx].cuda().contiguous()
            h=archive["shared"]["strong_state_history"][idx].cuda()
            p=torch.stack([a["strict_full"][idx] for a in archive["pred"].values()]).mean(0).cuda()
            b=p if arm=="zero_native" else archive["shared"]["native"][idx].cuda()
            torch.cuda.synchronize()
            now=perf_counter()
            observed=model(x,int(row.rate))
            torch.cuda.synchronize()
            elapsed=1000*(perf_counter()-now)
            cached=model.read(x,h,p,b,int(row.rate))
            change=(observed-cached).abs()
            report.append(dict(arm=arm,rate=int(row.rate),file=row.file,denoises=model.denoises,issue_ms=elapsed,
                               rmse=change.square().mean().sqrt().item(),max_abs=change.max().item()))
    table=pd.DataFrame(report)
    assert table.rmse.lt(.001).all() and table.max_abs.lt(.006).all()
    out=ROOT/"online.csv"
    table.to_csv(out,index=False)
    write(ROOT/"online.json",dict(code=sha_file(__file__),training=sha_file(LOCK),source=sha_file(source),
                                 table=sha_file(out),checks=len(table),target_reads=0))
    print(table.to_string(index=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("observations",type=Path,nargs="?")
    p.add_argument("forecast",type=Path,nargs="?")
    p.add_argument("--arm",choices=ARMS,default="signed")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--fold",type=int,choices=range(len(FOLDS)),default=0)
    p.add_argument("--rate",type=int,choices=(1,2),default=2)
    p.add_argument("--audit",action="store_true")
    args=p.parse_args()
    configure()
    if args.audit:
        audit()
        return
    if args.observations is None or args.forecast is None:
        p.error("observations and forecast paths are required")
    x=torch.as_tensor(np.load(args.observations,allow_pickle=False),dtype=torch.float32,device="cuda")
    model=Forecast(args.arm,args.fold,args.seed)
    output=model(x.unsqueeze(0).contiguous(),args.rate)[0]
    np.save(args.forecast,output.numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
