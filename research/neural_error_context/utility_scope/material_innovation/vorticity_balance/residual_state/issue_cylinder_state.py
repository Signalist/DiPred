"""Independently issue the trained 20-lead neural state using only observed velocity."""

import argparse
from importlib import util
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from cylinder_data import HERE, PRIOR, read
from episode_data import Support
from fit_cylinder_state import OUT, SNAPSHOTS, anchor, predict, restore
from fit_material import set_device
from history_basis import native_defaults
from kinematics_data import digest
from projected_phase import short_issues
from sequence_model import ARMS, MAIN, inputs, synthesize

TIMES = [99,66,33,0]


def frozen_spatial_issue(anchor_name):
    # The existing reverse-observer study has an identically named entry point.
    spec = util.spec_from_file_location("cylinder_previous_spatial",PRIOR/"issue_spatial.py")
    mod = util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SpatialIssue(anchor_name)


class Issue:
    def __init__(self, arm, seed=42):
        root = OUT/str(seed)
        stamp = json.loads((root/"receipt.json").read_text())
        assert stamp["model"]==digest(HERE/"sequence_model.py")
        assert stamp["archive"]==digest(HERE/"data_receipt.json")
        self.model = restore(arm,SNAPSHOTS[-1],root,stamp)
        self.arm = arm
        self.spatial = frozen_spatial_issue("history_endpoint" if arm=="history_only" else "midpoint")
        self.helper = Support()
        self.calls = []

    def __call__(self, x, rate):
        if x.ndim!=5 or tuple(x.shape[1:])!=(2,20,32,64) or not x.isfinite().all():
            raise ValueError("expected finite observations [N,2,20,32,64]")
        if rate not in (1,2):
            raise ValueError("rate must match the registered sampling factor 1 or 2")
        x = x.contiguous()
        native_defaults()
        if self.arm=="history_only":
            h = self.spatial.engine.run(x)
            middle,query,alternative = h,h,None
            expected = []
        else:
            bank = self.spatial.engine.forecast(x)
            middle = bank["midpoint"]
            query = bank["history_endpoint"] if self.arm=="history_query" else bank["native"]
            alternative = bank["native"]
            expected = TIMES
        self.calls = list(self.spatial.engine.steps)
        assert self.calls==expected
        table = pd.DataFrame(dict(rate=[rate]*len(x),dx=self.spatial.dx,dy=self.spatial.dy,dt=.02*rate))
        center = self.spatial.predict(x,middle,table,alternative)
        with torch.inference_mode():
            sup = short_issues(x,self.helper)
            h,v = inputs(x,center,query,sup,table.rate.to_numpy(),self.arm)
            delta,_ = self.model(h,v,self.arm)
            return center+synthesize(delta)


def audit(seed):
    root = OUT/str(seed)
    _,bank,index = next(e for e in read() if e[0]=="registered_replay")
    proof = []
    for arm in (MAIN,"motion_support","history_only"):
        engine = Issue(arm,seed)
        for rate,tab in index.groupby("rate"):
            pick = tab.index[~tab.file.duplicated()][:2].to_numpy()
            found = {k:v[pick] for k,v in bank.items() if k!="y"}
            selected = index.iloc[pick]
            expected = predict(engine.model,found,selected,arm)
            for j,m in enumerate(selected.to_dict("records")):
                x = found["x"][j:j+1]
                torch.cuda.synchronize()
                start = perf_counter()
                measured = engine(x,int(rate))
                torch.cuda.synchronize()
                ms = 1000*(perf_counter()-start)
                assert measured.shape==x.shape and measured.isfinite().all()
                err = (expected[j:j+1]-measured).abs().max().item()
                drift = (expected[j:j+1]-measured).square().mean().sqrt().item()
                assert err<.006 and drift<.001,(arm,rate,m["file"],err,drift)
                proof.append(dict(arm=arm,file=m["file"],rate=rate,boundary=m["boundary"],origin=m["origin"],
                                  denoise_calls=len(engine.calls),denoise_steps=engine.calls,abs_diff=err,
                                  rms_diff=drift,whole_issue_ms=ms))
    pd.DataFrame(proof).to_csv(root/"online.csv",index=False)
    stamp = dict(code=digest(Path(__file__)),trained=digest(root/"receipt.json"),
                 spatial_issue=digest(PRIOR/"issue_spatial.py"),online_windows=len(proof),
                 independent_confirmation_opened=0)
    (root/"online_receipt.json").write_text(json.dumps(stamp,indent=2)+"\n")
    print("Verified",len(proof),"observed-only four-call or zero-call forecasts",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("observation",nargs="?",type=Path)
    p.add_argument("forecast",nargs="?",type=Path)
    p.add_argument("--rate",type=int,choices=(1,2))
    p.add_argument("--arm",choices=ARMS,default=MAIN)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--audit",action="store_true")
    a=p.parse_args()
    set_device()
    if a.audit:
        audit(a.seed)
    else:
        if not all((a.observation,a.forecast,a.rate)):
            p.error("supply two NumPy files and --rate, or run --audit")
        x=torch.as_tensor(np.load(a.observation,allow_pickle=False),device="cuda",dtype=torch.float32)
        one=x.ndim==4
        y=Issue(a.arm,a.seed)(x[None] if one else x,a.rate).cpu().numpy()
        np.save(a.forecast,y[0] if one else y)
