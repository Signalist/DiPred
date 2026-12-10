"""Run a frozen numerical-cylinder probe from 20 observed velocity fields."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from data import HERE, read
from episode_data import Support
from fit_anchor_factor import OUT as ANCHORS, design, restore
from fit_material import set_device
from flow import configure
from history_basis import native_defaults
from kinematics_data import digest
from learned_basis import HISTORY
from neural_frozen_archive import NEURAL
from projected_phase import short_issues
from residual_neural import STRONG
from revision_data import ReferenceIssue
from screen import legal_prediction
from transport_directions import FOCAL, build

TIMES = [99,66,33,0]
ARMS = (FOCAL,"midpoint_balance")


def grid():
    binding = pd.read_csv(HERE/"windows.csv")
    g = binding[["dx","dy","x_coordinate_sha","y_coordinate_sha"]].drop_duplicates()
    assert len(g)==1
    return g.dx.iloc[0],g.dy.iloc[0]


class Issue:
    def __init__(self, arm):
        self.dx,self.dy = grid()
        self.arm = arm
        root = HERE/"results/full/receipt.json"
        stamp = json.loads(root.read_text())
        assert stamp["directions"] == digest(HERE/"transport_directions.py")
        self.weight = {int(k):torch.as_tensor(v[arm],device="cuda",dtype=torch.float64) for k,v in stamp["weights"].items()}
        fixed = json.loads((ANCHORS/"receipt.json").read_text())
        seed = "42"
        history = fixed["training"][seed]["history_base_history"]
        self.h = restore(ANCHORS/seed/"history_base_history.pt",history["weights"])
        native = fixed["source_issued_head_weights"][seed]["native_recurrent"]
        self.n = restore(NEURAL/native["path"],native["sha256"])
        self.reference = ReferenceIssue()
        self.support = Support()
        self.steps = []

    @torch.no_grad()
    def forecast(self, x):
        configure()
        self.steps.clear()
        hook = self.reference.native.native.net.net.register_forward_pre_hook(
            lambda _,a:self.steps.append(int(a[1][0])))
        try:
            field = self.reference(x)
        finally:
            hook.remove()
        assert self.steps==TIMES and self.reference.denoises==4*len(x)
        native_defaults()
        bank = dict(x=x,support=short_issues(x,self.support),**field)
        p = design(bank)
        h = bank[HISTORY]+self.h(*p["history_recurrent"],"history_recurrent")[0]
        n = bank[STRONG]+self.n(*p["native_recurrent"],"native_recurrent")[0]
        return dict(x=x,native=bank["native"],history_endpoint=h,native_endpoint=n,midpoint=.5*(h+n))

    def __call__(self, x, rate):
        if x.ndim!=5 or tuple(x.shape[1:])!=(2,20,32,64) or not x.isfinite().all():
            raise ValueError("expected finite physical velocity [N,2,20,32,64]")
        if rate not in (1,2):
            raise ValueError("supported registered cadence factors are 1 and 2")
        obs = self.forecast(x.contiguous())
        table = pd.DataFrame(dict(rate=[rate]*len(x),dx=self.dx,dy=self.dy,dt=.02*rate))
        return evaluate(obs,table,self.arm,self.weight)


def evaluate(field, index, arm, weight):
    direction,cue,_ = build(field,index)
    return legal_prediction(field["midpoint"],direction[arm],cue,index.rate.tolist(),weight)


def audit():
    _,bank,index = next(entry for entry in read() if entry[0]=="registered_replay")
    result = []
    for arm in ARMS:
        engine = Issue(arm)
        for rate,panel in index.groupby("rate"):
            i = panel.index[0]
            test = index.iloc[i:i+1]
            field = {k:v[i:i+1] for k,v in bank.items() if k!="y"}
            expected = evaluate(field,test,arm,engine.weight)
            x = field["x"]
            torch.cuda.synchronize()
            s = perf_counter()
            output = engine(x,int(rate))
            torch.cuda.synchronize()
            ms = (perf_counter()-s)*1000
            assert output.shape==x.shape and output.isfinite().all() and engine.steps==TIMES
            max_drift = float((expected-output).abs().max())
            rms = float((expected-output).square().mean().sqrt())
            assert max_drift<.005 and rms<.001
            result.append(dict(arm=arm,file=test.file.iloc[0],rate=rate,steps=engine.steps,calls=4,
                               max_abs_velocity=max_drift,rms_velocity=rms,latency_ms=ms))
    pd.DataFrame(result).to_csv(HERE/"online.csv",index=False)
    stamp = dict(code=digest(Path(__file__)),weights=digest(HERE/"results/full/receipt.json"),online_windows=len(result),
                 inputs="only observed 20 frames and registered geometry and cadence",independent_confirmation_opened=0)
    (HERE/"online_receipt.json").write_text(json.dumps(stamp,indent=2)+"\n")
    print("Verified",len(result),"cadence/arm standalone issues with four native calls",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("observation",type=Path,nargs="?")
    p.add_argument("forecast",type=Path,nargs="?")
    p.add_argument("--audit",action="store_true")
    p.add_argument("--rate",type=int,choices=(1,2))
    p.add_argument("--arm",choices=ARMS,default=FOCAL)
    a = p.parse_args()
    set_device()
    if a.audit:
        audit()
    else:
        if not all((a.observation,a.forecast,a.rate)):
            p.error("supply two NumPy files and --rate, or run --audit")
        x = torch.as_tensor(np.load(a.observation,allow_pickle=False),device="cuda",dtype=torch.float32)
        single = x.ndim==4
        y = Issue(a.arm)(x[None] if single else x,a.rate).detach().cpu().numpy()
        np.save(a.forecast,y[0] if single else y)
