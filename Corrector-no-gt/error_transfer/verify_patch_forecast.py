"""Compare the forecast entry point with archived per-origin results and count native stages."""
import argparse
from functools import partial
import json

import numpy as np
import pandas as pd
import torch

from flow import fields, records
from .data import ROOT, groups
from .local_pulse_credit import Trajectory
from .patch_coefficient_forecast import Forecast


@torch.inference_mode()
def run(moving=False,gated=False,unbounded=False,rate=False,late_release=False):
    forecast=Forecast
    tag="source_patch_chart"
    arm="energy_spatial"
    if late_release:
        from .gated_patch_forecast import Forecast as GatedForecast
        forecast=partial(GatedForecast,late_release=True)
        tag="late_release_patch_state"
        arm="spatial_released"
    elif rate:
        from .gated_patch_forecast import Forecast as GatedForecast
        forecast=partial(GatedForecast,rate=True)
        tag="patch_rate_state"
        arm="rate_spatial"
    elif unbounded:
        from .gated_patch_forecast import Forecast as GatedForecast
        forecast=partial(GatedForecast,unbounded=True)
        tag="unbounded_patch_state"
        arm="free_spatial"
    elif gated:
        from .gated_patch_forecast import Forecast as GatedForecast
        forecast=GatedForecast
        tag="gated_patch_state"
        arm="spatial"
    elif moving:
        from .moving_patch_forecast import Forecast as MovingForecast
        forecast=MovingForecast
        tag="moving_patch_state"
        arm="propagate"
    rows=[dict(r,start=k) for r in records("development") for k in (0,400) if r["frames"]>=k+420]
    results=[]
    for seed in (42,7):
        model=forecast(seed)
        stored=pd.read_csv(ROOT/"results"/f"{tag}_{seed}_windows.csv.gz").query(
            'dataset=="development" and panel=="paired400" and arm==@arm')
        expected=stored.set_index(["file","origin","t"]).mse.sort_index()
        actual=[]
        with Trajectory(model.native) as trace:
            # Mark each new trajectory at its first denoising label for multi-window inference.
            def reset(_,args):
                if int(args[1][0])==99:
                    assert not trace.stages or trace.stages==[99,66,33,0]
                    trace.stages.clear()
            hook=model.native.net.net.register_forward_pre_hook(reset,prepend=True)
            try:
                for batch in groups(rows,4):
                    seq=fields(batch,0,420)
                    published=model(seq[:,:,:20],400)
                    assert trace.stages==[99,66,33,0] and published.isfinite().all()
                    mse=(published-seq[:,:,20:]).unflatten(2,(20,20)).square().mean((1,3,4,5)).cpu().numpy()
                    for row,values in zip(batch,mse):
                        actual.extend((row["file"],row["start"],j*20,v) for j,v in enumerate(values))
            finally:
                hook.remove()
        check=pd.DataFrame(actual,columns=["file","origin","t","mse"]).set_index(["file","origin","t"]).mse.sort_index()
        assert expected.index.equals(check.index) and trace.calls==len(rows)*20*4
        np.testing.assert_allclose(check,expected,rtol=3.e-6,atol=2.e-9)
        results.append(dict(seed=seed,files=len({r["file"] for r in rows}),origins=len(rows),horizon=400,
                            windows=len(check),sample_denoiser_calls=trace.calls,
                            max_abs_mse_error=(expected-check).abs().max()))
    (ROOT/"results"/f"{tag}_forecast_verification.json").write_text(json.dumps(results,indent=2)+"\n")
    print(results,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    model=parser.add_mutually_exclusive_group()
    model.add_argument("--moving",action="store_true")
    model.add_argument("--gated",action="store_true")
    model.add_argument("--unbounded",action="store_true")
    model.add_argument("--rate",action="store_true")
    model.add_argument("--late-release",action="store_true")
    args=parser.parse_args()
    run(args.moving,args.gated,args.unbounded,args.rate,args.late_release)
