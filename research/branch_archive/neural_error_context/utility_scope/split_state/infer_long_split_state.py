"""Run the equal-budget Native state or parallel release from a 20-frame input."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from budget_split_state import OUT as EARLIER
from fit_dynamic import setup
from fit_split_state import predict
from infer_split_state import prepare
from issue_anchor import data, load_bundle
from kinematics_data import digest
from long_state_budget import ARMS, OUT as FIT, SEEDS, STEPS
from split_state_data import FROZEN, assemble


def readout(p,arm,seed,step):
    root=EARLIER if seed==FROZEN and arm=="parallel_native" else FIT
    weights=root/str(seed)/"deployment"/arm/f"step{step}.pt"
    velocity,_,z=predict(p,arm,weights)
    return dict(forecast=velocity.cpu(),frozen_split=p.centre.cpu(),arm=arm,seed=seed,step=step,
                state_rms=z.square().mean((1,3,4)).sqrt().cpu(),readout_sha256=digest(weights))


def smoke(path):
    r,x,s=data("simulation")
    ix=int(r.index[r.domain.eq("numerical_cylinder") & r.rate.eq(2)][0])
    cache,_=load_bundle("simulation",s)
    p,_=assemble(r,x,cache,np.array([ix]),s,"deployment","simulation",x)
    old=pd.read_csv(FIT/str(FROZEN)/"deployment"/"simulation"/"physical_leads.csv.gz")
    signature=r.iloc[ix].input_sha256
    outcomes={}
    for arm in ARMS:
        v=readout(p,arm,FROZEN,1440)
        valid=old[(old.input_sha256==signature)&(old.arm==arm)&(old.checkpoint==1440)].sort_values("lead")
        e=(v["forecast"]-x["y"][ix:ix+1]).square().mean((0,1,3,4)).numpy()
        assert valid.lead.tolist()==list(range(1,21))
        np.testing.assert_allclose(e,valid.mse.to_numpy(),rtol=1e-5,atol=2e-9)
        outcomes[arm]=dict(weight=v["readout_sha256"],per_lead_mse_max_delta=float(np.abs(e-valid.mse.to_numpy()).max()))
    write(path,dict(identity=signature,data_stamp=s,scope="known_simulation_cache",steps=1440,
                    outcomes=outcomes,code=digest(Path(__file__)),truth_used_in_readout=False,
                    new_native_denoises=0,new_confirmation_opened=0))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed",type=Path,nargs="?")
    p.add_argument("output",type=Path,nargs="?")
    p.add_argument("--seed",choices=SEEDS,type=int,default=42)
    p.add_argument("--step",choices=STEPS,type=int,default=1440)
    p.add_argument("--arm",choices=ARMS,default="one_native")
    p.add_argument("--rate",choices=(1,2),type=int,default=1)
    p.add_argument("--cache-smoke",type=Path)
    o=p.parse_args()
    setup()
    if o.cache_smoke:
        smoke(o.cache_smoke)
    else:
        if o.observed is None or o.output is None:
            p.error("Supply observation and output paths, or --cache-smoke.")
        observed=torch.load(o.observed,map_location="cpu",weights_only=True)
        q,ledger=prepare(observed,o.rate,False)
        with o.output.open("xb") as dest:
            torch.save(dict(**readout(q,o.arm,o.seed,o.step),**ledger),dest)
