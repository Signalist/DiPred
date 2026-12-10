"""Issue a physical 20-frame forecast with one frozen DiPred trajectory."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from episode_data import Support
from error_transfer.local_pulse_credit import Trajectory
from error_transfer.reflected_residual_training import Reference
from fit_material import set_device
from fit_state import restored
from flow import configure
from frozen_inputs import load_activity
from history_basis import XOnlyCenter, native_defaults
from kinematics_data import digest, physical
from learned_basis import ANCHOR, ARMS, HERE, OUT, features, inputs
from projected_phase import short_issues
from state_data import Native, OUT as STATE_OUT, UNIT
from train_directions import output, restore


class Issue:
    def __init__(self, arm, root=OUT, seed=42, step=720):
        self.arm = arm
        self.native = Native()
        self.history = XOnlyCenter()
        self.support = Support()
        self.simple = restored("simple_fit",42)
        identity = json.loads((STATE_OUT/"cache.json").read_text())["normalization"]
        self.mean = torch.as_tensor(identity["mean"],device="cuda").reshape(1,2,1,1,1)
        self.std = torch.as_tensor(identity["std"],device="cuda").reshape(1,2,1,1,1)
        path = root/str(seed)
        receipt = json.loads((path/"receipt.json").read_text())
        assert receipt["model"] == digest(HERE/"learned_basis.py")
        self.net = restore(path,arm,step,receipt["training"][arm]["weights"][str(step)])
        self.steps = ()

    @torch.inference_mode()
    def parts(self, x):
        if x.ndim != 5 or tuple(x.shape[1:]) != (2,20,32,64) or not x.isfinite().all():
            raise ValueError("expected finite physical velocity [N,2,20,32,64]")
        x = x.contiguous()
        native_defaults()
        history, _, choices, _ = self.history(x)
        support = short_issues(x,self.support)
        configure()
        steps = []
        handle = self.native.net.net.register_forward_pre_hook(lambda _,args:steps.append(int(args[1][0])))
        try:
            with Trajectory(self.native) as trace:
                native, _ = trace.issue(Reference(None),None,x,0)
                calls = trace.calls
        finally:
            handle.remove()
        self.steps = tuple(steps)
        assert self.steps == (99,66,33,0) and calls == 4*len(x)
        center = native+UNIT*self.simple.encoder((x-self.mean)/self.std,(native-self.mean)/self.std)
        native_defaults()
        proxy = physical(choices["empirical"]) if self.arm == "history_basis" else None
        f = features(x,physical(history),support,native,arm=self.arm,proxy=proxy)
        d,*_ = output(self.net,f,self.arm)
        return center,d,native

    @torch.inference_mode()
    def __call__(self, x):
        single = x.ndim == 4
        center,d,_ = self.parts(x[None] if single else x)
        return (center+d)[0] if single else center+d


@torch.inference_mode()
def audit(root,seed,step):
    bank,index,dependency = load_activity("development")
    bank["support"] = short_issues(bank["x"],Support())
    traces = []
    for arm in ARMS:
        model = Issue(arm,root,seed,step)
        for domain, sub in index[index.stratum.eq("transition")].groupby("domain"):
            ids = sub.index.to_numpy()[:3]
            x,y = (bank[k][ids] for k in ("x","y"))
            expected,*_ = output(model.net,inputs(bank,ids,arm),arm)
            cached,n0 = (bank[k][ids] for k in (ANCHOR,"native"))
            center,d,n = model.parts(x)
            correction_drift = float((expected-d).abs().max())
            center_drift = float((cached-center).abs().max())
            native_drift = float((n0-n).abs().max())
            error = abs(float((center+d-y).square().mean()/(cached+expected-y).square().mean())-1.)
            assert native_drift < .004 and center_drift < .004 and error < .012,(arm,domain,error)
            times = []
            for i in range(4):
                torch.cuda.synchronize()
                start = perf_counter()
                pred = model(x[0])
                torch.cuda.synchronize()
                assert pred.shape == x[0].shape and pred.isfinite().all()
                if i:
                    times.append((perf_counter()-start)*1e3)
            traces.append(dict(arm=arm,domain=domain,windows=len(ids),denoises=4,steps=list(model.steps),
                               cached_native_max=native_drift,cached_anchor_max=center_drift,
                               cached_update_max=correction_drift,mse_ratio_drift=error,batch_one_ms=np.median(times)))
    path = root/str(seed)
    pd.DataFrame(traces).to_csv(path/"online.csv",index=False)
    info = dict(code=digest(Path(__file__)),dependency=dependency,seed=seed,checkpoint=step,
                window_checks=sum(r["windows"] for r in traces),confirmation_files_opened=0,
                forecast_inputs=["observed_20_physical_frames"],denoise_schedule=[99,66,33,0])
    (path/"online.json").write_text(json.dumps(info,indent=2)+"\n")
    print("Actual physical window-arm replays",info["window_checks"],"each with four native denoises.",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=OUT)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--step",type=int,default=720)
    p.add_argument("--audit",action="store_true")
    p.add_argument("arm",choices=ARMS,nargs="?")
    p.add_argument("observed",type=Path,nargs="?")
    p.add_argument("forecast",type=Path,nargs="?")
    a = p.parse_args()
    set_device()
    if a.audit:
        audit(a.root,a.seed,a.step)
    else:
        if not (a.arm and a.observed and a.forecast):
            p.error("supply the arm, observed .npy and forecast .npy")
        x = torch.as_tensor(np.load(a.observed,allow_pickle=False),device="cuda",dtype=torch.float32)
        np.save(a.forecast,Issue(a.arm,a.root,a.seed,a.step)(x).cpu().numpy())
