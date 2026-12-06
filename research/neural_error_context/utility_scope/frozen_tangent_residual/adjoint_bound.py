"""Compute equal-budget physical orientation limits for the initial tangent, offline only."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from episode_data import Support
from flow import configure
from frozen_inputs import load_activity
from kinematics_data import device, digest
from latent_tangent_probe import STEPS
from learned_perturbation import ANCHOR, HERE, OUT, Proposal, make_inputs
from perturbation_smoke import center, differentiable_tangent
from projected_phase import short_issues, slices
from state_data import Native


OUTPUT=HERE/"adjoint"
NAMES=("anchor_mse","anchor_dynamic","actual_gain","adjoint_feasible_gain","same_norm_upper",
       "pointwise_upper","actual_alignment","learned_rms","maximum_input","signed_efficiency","output_energy","adjoint_rms")


def ms(v):
    return v.flatten(1).square().mean(1)


def mean_dot(a,b):
    return (a*b).flatten(1).mean(1)


def make_diagnosis(native,model,helper,data,index):
    fields=[]
    count=0
    max_dual_error=0.
    steps=[]
    h=native.net.net.register_forward_pre_hook(lambda _module,args:steps.append(int(args[1][0])))
    try:
        for p in slices(len(index),batch=6):
            x,q,c,y=(data[k][p] for k in ("x","native",ANCHOR,"y"))
            norm=(x-native.mean)/native.std
            e=y-c
            with torch.no_grad():
                u=4*model(make_inputs(x,short_issues(x,helper),False)[0])
            dummy=torch.zeros_like(norm).requires_grad_()
            steps.clear()
            primal,v=differentiable_tangent(native,norm,dummy)
            assert steps==list(STEPS)
            count+=4*len(x)
            scalar=mean_dot(center(v),e).sum()
            jacobian,=torch.autograd.grad(scalar,dummy)
            with torch.no_grad():
                steps.clear()
                p0,tan=differentiable_tangent(native,norm,u)
                assert steps==list(STEPS)
                count+=4*len(x)
                actual=center(tan)
                score=mean_dot(actual,e)
                dual=mean_dot(jacobian,u)*np.prod(e.shape[1:])
                maximum_delta=float((score-dual).abs().max())
                max_dual_error=max(max_dual_error,maximum_delta)
                assert torch.allclose(score,dual,atol=1e-8,rtol=1e-4),maximum_delta
                scale=u.square().sum((1,2,3,4),keepdim=True).sqrt()
                limit=jacobian.square().sum((1,2,3,4),keepdim=True).sqrt()
                optimal=scale*jacobian/limit.clamp_min(1e-14)
                ub=2*(scale*limit).flatten()
                ub2=8*jacobian.abs().flatten(1).sum(1)
                steps.clear()
                p1,w=differentiable_tangent(native,norm,optimal.clamp(-4,4))
                assert steps==list(STEPS)
                count+=4*len(x)
                assert torch.equal(primal,p0) and torch.equal(p0,p1) and (p1-q).abs().max()<2e-6
                ideal=center(w)
                dot=mean_dot(ideal,e)
                en=ms(ideal)
                fraction=(dot/en.clamp_min(1e-14)).clamp(0,1)
                gain=2*dot*fraction-en*fraction.square()
                vals=torch.stack((ms(e),ms(center(e)),2*score-ms(actual),gain,ub,ub2,score,ms(u).sqrt(),
                                  u.abs().flatten(1).max(1).values,2*score/ub.clamp_min(1e-10),
                                  ms(actual),ms(jacobian).sqrt()),dim=1).tolist()
                fields.extend(dict(row,**dict(zip(NAMES,value))) for row,value in zip(index.iloc[p].to_dict("records"),vals))
    finally:
        h.remove()
    return pd.DataFrame(fields),count,max_dual_error


def main():
    device()
    helper=Support()
    native=Native()
    configure()
    data,table,cache=load_activity("development")
    w=OUT/"42"/"learned_tangent.pt"
    identity=json.loads((OUT/"42"/"receipt.json").read_text())
    assert identity["models"]["learned_tangent"]["weights"]==digest(w)
    model=Proposal().cuda().eval()
    model.load_state_dict(torch.load(w,map_location="cpu"))
    windows,calls,delta=make_diagnosis(native,model,helper,data,table)
    assert len(windows)==42 and calls==len(windows)*12
    OUTPUT.mkdir(exist_ok=True)
    windows.to_csv(OUTPUT/"windows.csv",index=False)
    data=windows.groupby(["domain","stratum","file"])[list(NAMES)].mean().groupby(level=[0,1]).mean()
    for k in ("actual_gain","adjoint_feasible_gain","same_norm_upper","pointwise_upper"):
        data[k+"_full_pct"]=100*data[k]/data.anchor_mse
    data.to_csv(OUTPUT/"strata.csv")
    doc=dict(code=digest(Path(__file__)),activity_cache=cache,model=digest(w),
             offline_only=True,uses_true_future_residual_for_adjoint=True,native_evaluations=calls,
             maximum_adjoint_identity_error=delta,
             tested_windows=len(windows),confirmation_opened=0)
    (OUTPUT/"receipt.json").write_text(json.dumps(doc,indent=2)+"\n")
    print("Verified matched input-amplitude adjoint and feasible correction bounds on 42 real windows.",flush=True)


if __name__=="__main__":
    main()
