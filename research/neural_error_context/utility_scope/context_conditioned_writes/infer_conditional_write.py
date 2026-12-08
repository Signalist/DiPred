"""Issue one native DiPred trajectory and apply a locally conditioned readout."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from conditional_head import ARMS
from fit_conditional_writes import OUT, predict
from fit_dynamic import setup
from fit_mixed_piv import STEPS, subset
from infer_split_state import prepare
from kinematics_data import digest
from piv_bridge import SPLITS, loaded_bridge


@torch.inference_mode()
def apply(p, arm, step=1440, seed=42, fold="deployment"):
    weights = OUT / str(seed) / str(fold) / arm / f"step{step}.pt"
    torch.cuda.synchronize()
    start = perf_counter()
    forecast, correction, z = predict(p,arm,weights)
    torch.cuda.synchronize()
    return dict(forecast=forecast.cpu(), correction=correction.cpu(), reference=p.centre.cpu(),
                state_rms=z.square().mean((1,3,4)).sqrt().cpu(), arm=arm, seed=seed, step=step,
                weights=digest(weights), seconds_including_load=perf_counter()-start)


def smoke(dest):
    group, step, seed = 3, 1440, 42
    rows, all_features, truth, _, receipt = loaded_bridge(group)
    panel = rows.panel.eq("measured_expanded")
    x = np.flatnonzero(panel & rows.group.isin(SPLITS[group]) & rows.rate.eq(2))[:3]
    p = subset(all_features,x)
    key = rows.iloc[x[0]].input_sha256
    previous = pd.read_csv(OUT/str(seed)/str(group)/"measured_expanded"/"physical_leads.csv.gz")
    prefix = p.native.clone()
    prefix[:,:,10:] = prefix[:,:,10:].flip(2)
    data = {}
    for arm in ARMS:
        current = apply(p,arm,step,seed,group)
        changed = apply(replace(p,native=prefix),arm,step,seed,group)
        torch.testing.assert_close(current["forecast"][:,:,:10],changed["forecast"][:,:,:10],rtol=1e-6,atol=3e-8)
        reversed_result=apply(subset(p,[2,1,0]),arm,step,seed,group)
        torch.testing.assert_close(reversed_result["forecast"],current["forecast"].flip(0),rtol=2e-6,atol=4e-8)
        known = previous[previous.input_sha256.eq(key) & previous.checkpoint.eq(step) & previous.arm.eq(arm)].sort_values("lead")
        mse=(current["forecast"][:1]-truth[x[:1]].cpu()).square().mean((0,1,3,4)).numpy()
        assert known.lead.tolist()==list(range(1,21))
        np.testing.assert_allclose(mse,known.mse,rtol=5e-6,atol=1e-9)
        data[arm]=dict(max_lead_mse_gap=float(np.abs(mse-known.mse.to_numpy()).max()),
                       changed_late_feature_forecast_rms=float((current["forecast"]-changed["forecast"]).square().mean().sqrt()),
                       release_checkpoint=current["weights"])
    write(dest,dict(input_sha256=key, measured_cache=receipt, replays=data, code=digest(Path(__file__)),
                    causal_appendage_prefix_check=True, batch_permutation_check=True, future_used_in_inference=False,
                    new_native_denoises=0,new_confirmation_opened=0))


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("observed",type=Path,nargs="?")
    a.add_argument("output",type=Path,nargs="?")
    a.add_argument("--arm",choices=ARMS,default="local_additive")
    a.add_argument("--rate",choices=(1,2),type=int,default=1)
    a.add_argument("--step",choices=STEPS,type=int,default=1440)
    a.add_argument("--cache-smoke",type=Path)
    settings=a.parse_args()
    setup()
    if settings.cache_smoke:
        smoke(settings.cache_smoke)
    elif settings.observed is None or settings.output is None:
        a.error("Supply observation and output paths, or --cache-smoke.")
    else:
        obs=torch.load(settings.observed,map_location="cpu",weights_only=True)
        p,ledger=prepare(obs,settings.rate,False)
        with settings.output.open("xb") as f:
            torch.save(dict(**apply(p,settings.arm,settings.step),**ledger),f)
