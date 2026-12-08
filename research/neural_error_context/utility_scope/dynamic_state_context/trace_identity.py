"""Check deterministic scheduler identities from the native four forward calls."""

from fit_dynamic import HERE, setup

import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from context_data import load_groups
from fit_phase import save
from kinematics_data import digest
from revision_data import ReferenceIssue

OUT = HERE/"trace_identity"


@torch.inference_mode()
def run():
    _,[(meta,data)],_,identity = load_groups(with_shear=False)
    issue_class = ReferenceIssue.__init__.__globals__["Issue"]
    native_class = issue_class.__init__.__globals__["Native"]
    native = native_class()
    schedule = native.net.abar.double()
    stage_maps = []
    handle = native.net.net.register_forward_hook(
        lambda module,args,output: stage_maps.append((args[0].clone(),args[1].clone(),output.clone())))
    measurements = []
    try:
        for domain in ("rayleigh_benard","source"):
            positions = np.flatnonzero(meta.domain.eq(domain) & meta.panel.eq("activity"))[:2]
            assert len(positions)==2
            for row in positions:
                stage_maps.clear()
                x = data["x"][row:row+1].cuda().contiguous()
                actual = native(x)
                assert len(stage_maps)==4 and [int(k[1][0]) for k in stage_maps]==[99,66,33,0]
                assert torch.count_nonzero(stage_maps[0][0])==0
                traces = {}
                for level,(state,step,clean) in zip((3,2,1,0),stage_maps):
                    a = schedule[level]
                    eps = (state.double()-a.sqrt()*clean.double())/(1-a).sqrt()
                    traces[level] = (state.double(),clean.double(),eps,int(step[0]))
                case = meta.iloc[row]
                diff_cache = (actual-data["native"][row:row+1].cuda()).square().mean().sqrt().item()
                for level in (3,2,1):
                    _,estimate,epsilon,step = traces[level]
                    incoming,new_estimate,new_eps,next_step = traces[level-1]
                    a = schedule[level-1]
                    implied = (a/(1-a)).sqrt()*(estimate-new_estimate)
                    expected = a.sqrt()*estimate+(1-a).sqrt()*epsilon
                    torch.testing.assert_close(expected,incoming,atol=2e-6,rtol=2e-6)
                    torch.testing.assert_close(implied,new_eps-epsilon,atol=6e-6,rtol=4e-6)
                    measurements.append(dict(domain=domain,file=case.file,origin=case.origin,
                      member=case.member,input_sha256=case.input_sha256,stage=step,next_stage=next_step,
                      implied_noise_change_rms=(new_eps-epsilon).square().mean().sqrt().item(),
                      identity_rms=(new_eps-epsilon-implied).square().mean().sqrt().item(),
                      scheduler_rms=(expected-incoming).square().mean().sqrt().item(),cached_forecast_rms=diff_cache))
    finally:
        handle.remove()
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(measurements).to_csv(OUT/"identity.csv",index=False)
    implementation = inspect.getfile(type(native.net))
    issue = inspect.getfile(type(native))
    save(OUT,data=identity,definition=digest(HERE/"TRACE_IDENTITY.md"),code=digest(HERE/"trace_identity.py"),
         scheduler_source=digest(Path(implementation)),native_wrapper=digest(Path(issue)),
         native_weight=digest(Path(native_class.__init__.__globals__["CHECKPOINT"])),
         issued_windows=4,new_native_denoises=16,new_confirmation_opened=0,
         schedule=schedule.cpu().tolist(),initialization="native_zero")
    print(pd.DataFrame(measurements)[["identity_rms","scheduler_rms","cached_forecast_rms"]].max())


if __name__=="__main__":
    setup()
    run()
