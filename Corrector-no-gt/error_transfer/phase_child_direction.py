"""Fit a phase direction from a held-in part of actual next-window loss and replay it."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .conditional_window_score import BATCH
from .data import Episodes, groups
from .local_pulse_credit import Trajectory
from .parent_innovation_denoising_score import gain_difference
from .phase_residual_supervision import FRAMES, MAX_COEFFICIENT, R, decomposition, expand, model_for, tile_average
from .transport_split_score import METRICS, PULSES, measurements

TAG = "phase_child_direction"
MODES = ("zero", "learned", "current_fit", "child_matched_to_current", "child_matched_to_learned", "reverse_child")
AXES=(1,2,3,4)


def coefficient_rms(coef,energy):
    return (coef.square()*energy).mean(AXES).sqrt()


def normalize(grad, energy, dose):
    direction = -grad/energy.clamp_min(1.e-8)
    scale = direction.abs().amax(AXES,keepdim=True)
    direction = direction/scale.clamp_min(1.e-12)
    lo,hi = torch.zeros_like(dose),torch.full_like(dose,8192.)
    for _ in range(32):
        mid=(lo+hi)*.5
        u=(direction*mid[:,None,None,None,None]).clamp(-MAX_COEFFICIENT,MAX_COEFFICIENT)
        increase=coefficient_rms(u,energy)<dose
        lo,hi=torch.where(increase,mid,lo),torch.where(increase,hi,mid)
    return (direction*((lo+hi)*.5)[:,None,None,None,None]).clamp(-MAX_COEFFICIENT,MAX_COEFFICIENT)


def masks(field):
    t,y,x=torch.meshgrid(*(torch.arange(n,device=field.device) for n in field.shape[-3:]),indexing="ij")
    return (t%2==0)&((y+x)%2==0), (t%2==1)&((y+x)%2==1)


@torch.no_grad()
def trials(native,dev,seed):
    model,meta=model_for(native,seed,"ordered",last=True)
    cases=dev.cases(200,"dev")
    rows,shapes=[],[]
    with Trajectory(native) as trace:
        for batch in groups(cases,BATCH):
            series=dev.load(batch,200)
            start=series[:,:,:FRAMES].contiguous()
            h=start
            ctx=model.prepare(h)
            rep=model.prepare(h.repeat(len(MODES),1,1,1,1))
            center,unit=ctx[0][:2]
            labels=[dict(seed=seed,file=c["file"],condition=c["re"],origin=c["start"]) for c in batch]
            for t in range(0,200,FRAMES):
                if t not in PULSES:
                    h,_=trace.issue(model,ctx,h,t)
                    continue
                trace.stages.clear()
                raw,a,b=model.core.issue(native,ctx[0],h,t)
                assert trace.stages==[99,66,33,0]
                base,num,coef,basis=model.parts(ctx,h,raw,a,b)
                current=series[:,:,t+FRAMES:t+2*FRAMES]
                later=series[:,:,t+2*FRAMES:t+3*FRAMES]
                oracle,_,_=decomposition((current-center)/unit-base,basis)
                fit,held=masks(later)
                energy=tile_average(basis.square())

                def publish(z):
                    return (raw+a+(b+(num+expand(z)*basis)*unit)).contiguous()

                with torch.enable_grad():
                    origin=torch.zeros_like(coef,requires_grad=True)
                    child,_=trace.issue(model,ctx,publish(origin),t+FRAMES)
                    loss=((child[:,:,fit]-later[:,:,fit])/unit.flatten()[:,None,None]).square().sum()
                    gradient,=torch.autograd.grad(loss,(origin,))
                    assert gradient.isfinite().all()
                child_oracle=normalize(gradient,energy,coefficient_rms(oracle,energy))
                child_small=normalize(gradient,energy,coefficient_rms(coef,energy))
                coefficients=(torch.zeros_like(coef),coef,oracle,child_oracle,child_small,-child_oracle)
                outputs=[publish(c) for c in coefficients]
                reissued,_=trace.issue(model,rep,torch.cat(outputs),t+FRAMES)
                for mode,c,p,n in zip(MODES,coefficients,outputs,reissued.split(len(batch))):
                    stats=torch.cat((measurements(p,current),measurements(n,later),
                                     (n[:,:,held]-later[:,:,held]).square().mean((1,2))[:,None]),1)
                    for key,v,r in zip(labels,stats.tolist(),coefficient_rms(c,energy).tolist()):
                        rows.append(dict(**key,t=t,mode=mode,current_mse=v[0],next_mse=v[2],
                                         next_four_frame_mse=v[3],next_held_mse=v[4],direction_rms=r))
                dot=(coef*child_oracle*energy).mean(AXES)
                learned_rms=coefficient_rms(coef,energy)
                oracle_rms=coefficient_rms(child_oracle,energy)
                cosine=dot/(learned_rms*oracle_rms).clamp_min(1.e-18)
                for key,c,norm in zip(labels,cosine.tolist(),gradient.flatten(1).norm(dim=1).tolist()):
                    shapes.append(dict(**key,t=t,cosine=c,child_gradient_norm=norm))
                h=outputs[1]
        expected=len(cases)*4*(200//FRAMES + len(PULSES)*(1+len(MODES)))
        assert trace.calls==expected
    frame=pd.DataFrame(rows)
    frame.to_csv(R/f"{TAG}_{seed}_windows.csv.gz",index=False)
    pd.DataFrame(shapes).to_csv(R/f"{TAG}_{seed}_geometry.csv",index=False)
    (R/f"{TAG}_{seed}_budget.json").write_text(json.dumps(dict(
        seed=seed,checkpoint=meta["sha256"],backbone=sha(CHECKPOINT),code=sha(Path(__file__)),
        pulses=PULSES,modes=MODES,cases=len(cases),sample_denoiser_calls=expected),indent=2)+"\n")
    print(frame.groupby("mode").direction_rms.mean().round(6).to_string(),flush=True)
    out=[]
    for window,chunk in [("all",frame),*frame.groupby("t")]:
        for metric in ("current_mse","next_mse","next_held_mse","next_four_frame_mse"):
            q=chunk.groupby(["condition","file","mode"])[metric].mean().unstack("mode")
            compares=[(m,"zero") for m in MODES[1:]]+[("child_matched_to_current","current_fit"),
                ("child_matched_to_current","reverse_child"),("child_matched_to_learned","learned")]
            for mode,reference in compares:
                cost=(-q).assign(field_energy=q[reference])
                out.append(dict(seed=seed,window=window,metric=metric,mode=mode,control=reference,
                                **gain_difference(cost,mode,reference)))
    s=pd.DataFrame(out)
    s.to_csv(R/f"{TAG}_{seed}_paired.csv",index=False)
    print(s.query('window=="all" and metric in ["current_mse","next_mse","next_held_mse"]')
          .round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    trials(Native(),Episodes("dipred","dev"),a.seed)
