"""Issue a motion-state correction without computing short hindcasts."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from cylinder_data import BASE, HERE, read
from fit_cylinder_state import SNAPSHOTS, predict, restore
from fit_material import set_device
from issue_cylinder_state import TIMES, frozen_spatial_issue
from kinematics_data import digest
from motion_controls import RESULTS, transformed

MODE = "motion_only"
NETWORK = "native_k4"


class MotionIssue:
    def __init__(self, seed=42):
        receipt = json.loads((RESULTS/"receipt.json").read_text())
        assert receipt["code"]==digest(HERE/"motion_controls.py")
        entry = receipt["parameters"][MODE][str(seed)]
        self.model = restore(NETWORK,SNAPSHOTS[-1],RESULTS/MODE/str(seed),{"heads":{NETWORK:entry}})
        self.multiplier = {int(k):v for k,v in receipt["input_scale"].items()}
        self.spatial = frozen_spatial_issue("midpoint")
        self.calls = []

    def __call__(self, x, rate):
        if x.ndim!=5 or tuple(x.shape[1:])!=(2,20,32,64) or not x.isfinite().all():
            raise ValueError("expected finite observations [N,2,20,32,64]")
        if rate not in (1,2):
            raise ValueError("rate must match the registered sampling factor 1 or 2")
        x = x.contiguous()
        known = self.spatial.engine.forecast(x)
        self.calls = list(self.spatial.engine.steps)
        assert self.calls==TIMES
        metadata = pd.DataFrame(dict(rate=[rate]*len(x),dx=self.spatial.dx,dy=self.spatial.dy,dt=.02*rate))
        center = self.spatial.predict(x,known["midpoint"],metadata,known["native"])
        bank = dict(x=x,native=known["native"],**{BASE:center})
        return self.point(bank,metadata)

    def point(self, bank, metadata):
        return predict(self.model,transformed(bank,metadata,MODE,self.multiplier),metadata,NETWORK)


def audit():
    _,bank,index = next(a for a in read() if a[0]=="registered_replay")
    engine = MotionIssue()
    notes = []
    for rate,g in index.groupby("rate"):
        origins = g.index[~g.file.duplicated()][:2]
        for i in origins:
            fields = {k:v[i:i+1] for k,v in bank.items() if k in ("x","native",BASE)}
            expect = engine.point(fields,index.iloc[i:i+1])
            torch.cuda.synchronize()
            t = perf_counter()
            issued = engine(fields["x"],int(rate))
            torch.cuda.synchronize()
            ms = 1e3*(perf_counter()-t)
            gap = float((issued-expect).abs().max())
            assert gap<.006 and issued.isfinite().all() and engine.calls==TIMES
            notes.append(dict(file=index.loc[i,"file"],origin=index.loc[i,"origin"],rate=rate,
                              issue_ms=ms,abs_diff=gap,denoise_calls=len(engine.calls),denoise_steps=engine.calls))
    pd.DataFrame(notes).to_csv(RESULTS/"online.csv",index=False)
    stamp = dict(code=digest(Path(__file__)),training=digest(RESULTS/"receipt.json"),windows=len(notes),
                 deployed_hindcasts=0,independent_confirmation_opened=0)
    (RESULTS/"online_receipt.json").write_text(json.dumps(stamp,indent=2)+"\n")
    print("Verified",len(notes),"motion-only four-denoise forecasters",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("observation",nargs="?",type=Path)
    p.add_argument("forecast",nargs="?",type=Path)
    p.add_argument("--rate",type=int,choices=(1,2))
    p.add_argument("--audit",action="store_true")
    a=p.parse_args()
    set_device()
    if a.audit:
        audit()
    else:
        if not all((a.observation,a.forecast,a.rate)):
            p.error("supply two NumPy files and --rate, or run --audit")
        x=torch.as_tensor(np.load(a.observation,allow_pickle=False),device="cuda",dtype=torch.float32)
        solo=x.ndim==4
        y=MotionIssue()(x[None] if solo else x,a.rate).cpu().numpy()
        np.save(a.forecast,y[0] if solo else y)
