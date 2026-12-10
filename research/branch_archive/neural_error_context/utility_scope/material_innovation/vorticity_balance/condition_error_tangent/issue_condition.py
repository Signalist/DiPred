"""Observed-input CLI for the frozen condition-probe readout."""
import argparse
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from condition_issue import Native,conditioned_issue,directions,native_defaults,native_map,load_tangents,STEPS
from condition_readout import ARMS,LOCK,ROOT,checkpoint,forecast,ready,support_fields
from issue_attention import Forecast as FrozenHistoryPath
from kinematics_data import physical
from matched_modality import paths,validate
from ridge_data import FOLDS
from scale_screen import feature_views,frozen_center,restore
from train_prefix import configure


class Issuer:
    def __init__(self,arm,fold,seed):
        self.history=FrozenHistoryPath("zero_native",fold,42)
        self.native=None if arm=="zero_native" else Native()
        self.arm,self.fold,self.seed=arm,fold,seed
        self.steps=[]
        self.native_ms=0
        if self.native is not None:
            self.hook=self.native.net.net.register_forward_pre_hook(lambda _,args:self.steps.append(int(args[1][0])))

    @torch.no_grad()
    def read(self,x,history,strict,b,d,rate):
        scale=torch.full((len(x),),rate,device=x.device)
        h=frozen_center(x,history,strict,strict,scale,self.fold,42,self.history.previous)
        old=restore(42,self.fold,"zero_native",320)
        base=h+old(feature_views(x,history,strict,strict,scale)["zero_native"])
        batch=SimpleNamespace(observed=x,anchor=base,native=b,strict=strict,rows=[{"rate":rate} for _ in x])
        local=support_fields(x,self.history.helper)
        value=ready(batch,d,self.arm,local)
        return forecast(value,base,checkpoint(self.seed,self.fold,self.arm),320)

    @torch.no_grad()
    def __call__(self,x,rate):
        native_defaults()
        assert x.shape[1:]==(2,20,32,64) and x.isfinite().all() and rate in (1,2)
        h=physical(self.history.center(x)[0])
        p=torch.stack([m(x,rate) for m in self.history.strict]).mean(0)
        assert self.history.center.issue.native is None
        assert all(not m.source.spatial.engine.steps for m in self.history.strict)
        self.steps.clear()
        d=None
        if self.native is None:
            b=p
        else:
            if self.arm=="point_change":
                condition=(x-self.native.mean)/self.native.std
                torch.cuda.synchronize()
                time=perf_counter()
                b=native_map(self.native,condition,torch.zeros_like(condition))
            else:
                direction=directions(x,self.history.helper)[self.arm]
                torch.cuda.synchronize()
                time=perf_counter()
                b,d=conditioned_issue(self.native,x,direction)
            torch.cuda.synchronize()
            self.native_ms=(perf_counter()-time)*1000
            assert self.steps==list(STEPS)
        return self.read(x,h,p,b,d,rate)


def audit():
    path,_=paths()
    validate(path)
    q=torch.load(path,map_location="cpu",weights_only=False)
    issued=load_tangents()
    assert q["rows"]==issued["rows"]
    meta=pd.DataFrame(q["rows"])
    selected=meta[meta.group.astype(int).isin(FOLDS[0])].drop_duplicates("rate")
    assert len(selected)==2
    rows=[]
    for arm in ("aligned","point_change","zero_native"):
        model=Issuer(arm,0,42)
        for i,row in selected.iterrows():
            k=slice(i,i+1)
            x=q["x"][k].cuda().contiguous()
            h=q["shared"]["strong_state_history"][k].cuda()
            p=torch.stack([v["strict_full"][k] for v in q["pred"].values()]).mean(0).cuda()
            b=p if arm=="zero_native" else q["shared"]["native"][k].cuda()
            d=issued["fields"][arm][k].cuda() if arm in issued["fields"] else None
            a=model(x,int(row.rate))
            c=model.read(x,h,p,b,d,int(row.rate))
            err=(a-c).abs()
            rows.append(dict(arm=arm,rate=int(row.rate),file=row.file,native_ms=model.native_ms,
                             denoises=len(model.steps),rmse=err.square().mean().sqrt().item(),peak=err.max().item()))
    table=pd.DataFrame(rows)
    assert table.rmse.lt(.0001).all() and sorted(table.denoises.tolist())==[0,0,4,4,4,4]
    out=ROOT/"online.csv"
    table.to_csv(out,index=False)
    write(ROOT/"online.json",dict(code=sha_file(__file__),lock=sha_file(LOCK),observed=sha_file(path),
          table=sha_file(out),windows=len(table),denoises=int(table.denoises.sum()),target_reads=0))
    print(table.to_string(index=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("observations",type=Path,nargs="?")
    p.add_argument("forecast",type=Path,nargs="?")
    p.add_argument("--arm",choices=ARMS,default="aligned")
    p.add_argument("--fold",choices=range(3),type=int,default=0)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--rate",choices=(1,2),type=int,default=2)
    p.add_argument("--audit",action="store_true")
    a=p.parse_args()
    configure()
    if a.audit:
        audit()
        return
    if a.observations is None or a.forecast is None:
        p.error("both input observations and output forecast are required")
    x=torch.as_tensor(np.load(a.observations,allow_pickle=False),device="cuda",dtype=torch.float32)
    assert x.shape==(2,20,32,64)
    result=Issuer(a.arm,a.fold,a.seed)(x.unsqueeze(0).contiguous(),a.rate)
    np.save(a.forecast,result[0].numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
