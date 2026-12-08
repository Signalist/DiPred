"""Run a legal 20-frame query router after exactly one Native trajectory."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from fit_additive_history_query import measured
from fit_dynamic import setup
from fit_history_action import OUT as OBSERVED_HISTORY
from fit_mixed_piv import STEPS,subset
from fit_phase import trusted
from fit_query_gate import OUT,forecast
from infer_split_state import prepare
from issue_anchor import data
from kinematics_data import digest
from piv_bridge import CACHE,OUT as BRIDGE,SPLITS,loaded_bridge
from query_gate import ARMS,candidates,requery


@torch.inference_mode()
def apply(package,arm,checkpoint):
    torch.cuda.synchronize()
    start=perf_counter()
    field,delta,z,g=forecast(package,arm,checkpoint)
    torch.cuda.synchronize()
    return dict(forecast=field.cpu(),delta=delta.cpu(),gate=g.cpu(),state=z.cpu(),
                anchor=package.centre.cpu(),readout_time=perf_counter()-start,weights=digest(checkpoint))


def smoke(dest):
    rows,_,_=data("source")
    seal=trusted(BRIDGE,"roster.csv.gz")
    blob=CACHE/seal["cache"]
    assert digest(blob)==seal["cache_sha256"]
    data_=torch.load(blob,map_location="cpu",weights_only=True)
    m,p,y,_,_=loaded_bridge(3)
    p,h=measured(p,data_,3,rows)
    q=np.flatnonzero(m.panel.eq("measured_expanded")&m.group.isin(SPLITS[3]))[:4]
    pack=subset(p,q)
    j=torch.arange(len(q),device=p.native.device)
    out=OUT/"42"/"3"
    compared=pd.read_csv(out/"measured_expanded"/"physical_leads.csv.gz")
    key=m.iloc[q[0]].input_sha256
    flip_n,flip_h=pack.native.clone(),pack.history.clone()
    flip_n[:,:,10:]=flip_n[:,:,10:].flip(2)
    flip_h[:,:,10:]=flip_h[:,:,10:].flip(2)
    proof={}
    for arm in ARMS:
        point=out/arm/"step1440.pt"
        primary=apply(pack,arm,point)
        later=apply(replace(pack,native=flip_n,history=flip_h),arm,point)
        torch.testing.assert_close(primary["forecast"][:,:,:10],later["forecast"][:,:,:10],atol=2e-7,rtol=1e-6)
        torch.testing.assert_close(primary["gate"][:,:,:10],later["gate"][:,:,:10],atol=2e-7,rtol=1e-6)
        alternate=apply(subset(pack,[3,0,1,2]),arm,point)
        torch.testing.assert_close(primary["forecast"][[3,0,1,2]],alternate["forecast"],atol=2e-7,rtol=1e-6)
        n,_,v,q_=candidates(pack,j)
        gate=primary["gate"].to(v.device)
        mixed=requery(n,v,q_,gate)[:,10:12].sinh()
        energy=mixed.square().sum((1,3,4))
        target=torch.lerp(q_.square(),v.square(),gate).sum((1,3,4))
        torch.testing.assert_close(energy,target,atol=2e-6,rtol=2e-5)
        mse=(primary["forecast"][:1]-y[q[:1]].cpu()).square().mean((0,1,3,4))
        expected=compared[compared.input_sha256.eq(key)&compared.arm.eq(arm)&compared.checkpoint.eq(1440)].sort_values("lead")
        assert expected.lead.tolist()==list(range(1,21))
        np.testing.assert_allclose(mse.numpy(),expected.mse,atol=2e-9,rtol=5e-6)
        proof[arm]=dict(weights=primary["weights"],max_physical_mse_difference=float(abs(mse.numpy()-expected.mse).max()),
                        max_coarse_energy_error=float((energy-target).abs().max()))
    write(dest,dict(cache=seal["cache_sha256"],input_sha256=key,frozen_history=h,first_ten_invariant=True,
                    batch_reorder=True,label_after_inference=True,code=digest(Path(__file__)),
                    arms=proof,new_native_denoises=0,new_confirmation_opened=0))


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("observed",type=Path,nargs="?")
    a.add_argument("output",type=Path,nargs="?")
    a.add_argument("--arm",choices=ARMS,required=False,default="local_signed_query")
    a.add_argument("--seed",choices=(42,7,109),type=int,default=42)
    a.add_argument("--rate",choices=(1,2),type=int,default=1)
    a.add_argument("--checkpoint",choices=STEPS,type=int,default=1440)
    a.add_argument("--cache-smoke",type=Path)
    x=a.parse_args()
    setup()
    if x.cache_smoke:
        smoke(x.cache_smoke)
    elif x.observed is None or x.output is None:
        a.error("Provide observed/output paths or --cache-smoke.")
    else:
        weights=OUT/str(x.seed)/"deployment"/x.arm/f"step{x.checkpoint}.pt"
        trusted(weights.parent,weights.name)
        obs=torch.load(x.observed,map_location="cpu",weights_only=True)
        package,timing=prepare(obs,x.rate,True)
        result=apply(package,x.arm,weights)
        result.update(timing,query_arm=x.arm,second_history_sha256=
                      digest(OBSERVED_HISTORY/"7"/"deployment"/"fit"/"step480.pt"))
        with x.output.open("xb") as f:
            torch.save(result,f)
