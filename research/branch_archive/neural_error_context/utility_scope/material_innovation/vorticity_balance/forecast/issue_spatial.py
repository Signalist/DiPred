"""Issue the matched spatial competitor with the supported zero/four native paths."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from data import HERE, read
from fit_material import set_device
from issue_anchor import HistoryAnchorIssue
from issue_transport import Issue as FrozenIssue, grid, TIMES
from kinematics_data import digest
from screen import legal_prediction
from smoothing_scope import filters

ANCHORS = ("midpoint","history_endpoint")


class SpatialIssue:
    def __init__(self, anchor):
        self.anchor = anchor
        self.engine = FrozenIssue("native_balance") if anchor=="midpoint" else HistoryAnchorIssue("history_base_history")
        self.dx,self.dy = grid()
        source = HERE/"smoothing_scope/receipt.json"
        table = json.loads(source.read_text())
        assert table["code"]==digest(HERE/"smoothing_scope.py")
        self.weights = {int(rate):torch.as_tensor(record["space"],dtype=torch.float64,device="cuda")
                        for rate,record in table["weights"][anchor].items()}

    def predict(self, x, center, meta, alternate=None):
        candidate,feat = filters(x,center,meta,alternate)
        return legal_prediction(center,candidate["space"],feat,meta.rate,self.weights)

    def __call__(self, x, rate):
        if x.ndim!=5 or tuple(x.shape[1:])!=(2,20,32,64) or not x.isfinite().all():
            raise ValueError("expected finite physical velocity [N,2,20,32,64]")
        if rate not in (1,2):
            raise ValueError("supported registered cadence factors are 1 and 2")
        alternate = None
        if self.anchor=="history_endpoint":
            center = self.engine.run(x.contiguous())
            assert self.engine.steps==[]
        else:
            bank = self.engine.forecast(x.contiguous())
            center,alternate = bank["midpoint"],bank["native"]
            assert self.engine.steps==TIMES
        table = pd.DataFrame(dict(rate=[rate]*len(x),dx=self.dx,dy=self.dy,dt=.02*rate))
        return self.predict(x,center,table,alternate)


def audit():
    _,bank,meta = next(a for a in read() if a[0]=="registered_replay")
    notes=[]
    for anchor in ANCHORS:
        issue = SpatialIssue(anchor)
        for rate,g in meta.groupby("rate"):
            i = g.index[0]
            x = bank["x"][i:i+1]
            alternate = bank["native"][i:i+1] if anchor=="midpoint" else None
            expected = issue.predict(x,bank[anchor][i:i+1],meta.iloc[i:i+1],alternate)
            torch.cuda.synchronize()
            s=perf_counter()
            actual = issue(x,int(rate))
            torch.cuda.synchronize()
            elapsed = (perf_counter()-s)*1000
            raw = float((actual-expected).abs().max())
            assert raw<.005
            notes.append(dict(anchor=anchor,rate=rate,file=meta.file.iloc[i],max_field_delta=raw,
                              latency_ms=elapsed,timesteps=issue.engine.steps,native_calls=len(issue.engine.steps)))
    path = HERE/"smoothing_scope"
    pd.DataFrame(notes).to_csv(path/"online.csv",index=False)
    stamp = dict(code=digest(Path(__file__)),probe=digest(path/"receipt.json"),windows=len(notes),observed_only=True,
                 independent_confirmation_opened=0)
    (path/"online_receipt.json").write_text(json.dumps(stamp,indent=2)+"\n")
    print("Verified",len(notes),"zero/four-call observed-only spatial issues",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("observation",nargs="?",type=Path)
    p.add_argument("forecast",nargs="?",type=Path)
    p.add_argument("--audit",action="store_true")
    p.add_argument("--anchor",choices=ANCHORS,default="midpoint")
    p.add_argument("--rate",type=int,choices=(1,2))
    a=p.parse_args()
    set_device()
    if a.audit:
        audit()
    else:
        if not all((a.observation,a.forecast,a.rate)):
            p.error("supply two NumPy files and --rate, or run --audit")
        x=torch.as_tensor(np.load(a.observation,allow_pickle=False),device="cuda",dtype=torch.float32)
        scalar=x.ndim==4
        y=SpatialIssue(a.anchor)(x[None] if scalar else x,a.rate).detach().cpu().numpy()
        np.save(a.forecast,y[0] if scalar else y)
