"""Test temporal retiming of released velocity, with held pixels and native replays."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F

from flow import CHECKPOINT, Native, sha
from .data import Episodes, ROOT, groups
from .local_pulse_credit import Trajectory
from .matched_full_score import load
from .parent_innovation_denoising_score import gain_difference
from .transport_split_score import METRICS, PULSES, measurements

TAG = "monotone_time_warp"
R = ROOT / "results"
FRAMES = 20
BATCH = 4
TILES = (3, 4, 8)  # three free interior time knots and two fixed endpoints
SHIFT = 2.
AMPLITUDE = .4
STEPS = 48
FIT = ("warp", "moment_preserving", "smooth", "amplitude", "tangent")
ALL = ("native_release", *FIT, "reverse")
AXES = (1,2,3,4)


def offset(theta, shape):
    """Two anchored endpoints and bounded internal knots imply strictly increasing time."""
    knots = F.pad(theta.tanh(), (0,0,0,0,1,1))
    return SHIFT*F.interpolate(knots, size=shape, mode="trilinear", align_corners=True)


def retime(v, shift):
    t = torch.arange(FRAMES,device=v.device,dtype=v.dtype)[None,None,:,None,None]
    where = (t+shift).clamp(0,FRAMES-1)
    left = where.floor().long()
    right = (left+1).clamp_max(FRAMES-1)
    low = v.gather(2,left.expand_as(v))
    high = v.gather(2,right.expand_as(v))
    return torch.lerp(low,high,where-left)


def centered(v):
    return v-v.mean(2,keepdim=True)


def preserve_moments(original, reissued):
    wave = centered(reissued)
    wanted = centered(original).square().mean(2,keepdim=True)
    actual = wave.square().mean(2,keepdim=True)
    return original.mean(2,keepdim=True) + wave*(wanted/actual.clamp_min(1.e-12)).sqrt()


def render(field, shift, lane):
    if lane=="warp":
        return retime(field,shift)
    if lane=="moment_preserving":
        return preserve_moments(field,retime(field,shift))
    if lane=="smooth":
        return .5*(retime(field,shift)+retime(field,-shift))
    if lane=="amplitude":
        return field+(AMPLITUDE/SHIFT)*shift*centered(field)
    padded = F.pad(field,(0,0,0,0,1,1),mode="replicate")
    return field+.5*shift*(padded[:,:,2:]-padded[:,:,:-2])


def masks(field):
    t,y,x=torch.meshgrid(*(torch.arange(n,device=field.device) for n in field.shape[-3:]),indexing="ij")
    fit = (t%2==0) & ((y+x)%2==0)
    held = (t%2==1) & ((y+x)%2==1)
    return fit, held


def optimize(field, actual, scale):
    fit, _ = masks(field)
    # The fit never indexes target values at held sites.
    observed = actual[:,:,fit]
    normalization = field.new_zeros((len(field),1,*TILES))
    with torch.enable_grad():
        start = normalization.repeat(len(FIT),1,1,1,1)
        theta=(start+.04).requires_grad_()
        opt=torch.optim.Adam([theta],lr=.085)
        reference=(field[:,:,fit]-observed).square().mean((1,2))
        retained=reference.repeat(len(FIT))
        best=start
        for step in range(STEPS+1):
            clock=offset(theta,field.shape[-3:])
            releases=[render(field,c,op) for op,c in zip(FIT,clock.split(len(field)))]
            errors=torch.cat([(p[:,:,fit]-observed).square().mean((1,2)) for p in releases])
            with torch.no_grad():
                active=errors<retained
                retained=torch.minimum(retained,errors.detach())
                best=torch.where(active[:,None,None,None,None],theta.detach(),best)
            if step<STEPS:
                opt.zero_grad(set_to_none=True)
                (errors/scale.square().reshape(len(field)).repeat(len(FIT))).mean().backward()
                assert theta.grad is not None and torch.isfinite(theta.grad).all()
                opt.step()
    clock=offset(best,field.shape[-3:])
    fitted=dict(zip(FIT,clock.split(len(field))))
    fields=dict(native_release=field,**{op:render(field,p,op) for op,p in fitted.items()},
                reverse=retime(field,-fitted["warp"]))
    fitted["reverse"]=-fitted["warp"]
    fitted["native_release"]=torch.zeros_like(fitted["warp"])
    return fields, fitted


def audit():
    x=torch.arange(FRAMES,device="cuda",dtype=torch.float64)[None,None,:,None,None]
    field=x.expand(1,2,FRAMES,8,16).contiguous()
    rng=torch.Generator(device="cuda").manual_seed(8091)
    params=3*torch.randn(1,1,*TILES,device="cuda",dtype=torch.float64,generator=rng)
    shift=offset(params,field.shape[-3:])
    torch.testing.assert_close(retime(field,shift),field+shift)
    assert shift[:,:,0].count_nonzero()==0 and shift[:,:,-1].count_nonzero()==0
    assert min((field+shift).diff(dim=2).amin(),(field-shift).diff(dim=2).amin())>0
    keep=render(field,shift,"moment_preserving")
    torch.testing.assert_close(keep.mean(2),field.mean(2),rtol=0,atol=1.e-13)
    torch.testing.assert_close(centered(keep).square().mean(2),centered(field).square().mean(2),rtol=1.e-12,atol=1.e-12)
    fit, held=masks(field)
    assert not (fit&held).any() and int(fit.sum())==int(held.sum())
    scale=torch.ones(1,1,1,1,1,device=field.device,dtype=field.dtype)
    future=field+.25*torch.sin(field)
    modified=future.clone()
    modified[:,:,held]+=8.
    _,first=optimize(field,future,scale)
    _,second=optimize(field,modified,scale)
    for key in FIT:
        torch.testing.assert_close(first[key],second[key],rtol=0,atol=2.e-12)
    state=dict(anchored_ends=True,time_strictly_increasing=True,held_truth_unchanged=True,
               constrained_output_moments=True,minimum_spacing=float((field+shift).diff(dim=2).min()))
    (R/f"{TAG}_audit.json").write_text(json.dumps(state,indent=2)+"\n")


@torch.no_grad()
def run(native, dev, seed):
    model, digest, _=load(native,"independent",seed)
    cases=dev.cases(200,"dev")
    rows=[]
    with Trajectory(native) as trace:
        for batch in groups(cases,BATCH):
            seq=dev.load(batch,200)
            prefix=seq[:,:,:FRAMES].contiguous()
            ctx=model.prepare(prefix)
            follow_ctx=model.prepare(prefix.repeat(len(ALL),1,1,1,1))
            h=prefix
            keys=[dict(seed=seed,condition=c["re"],origin=c["start"],file=c["file"]) for c in batch]
            for t in range(0,200,FRAMES):
                h,_=trace.issue(model,ctx,h,t)
                if t not in PULSES:
                    continue
                y=seq[:,:,t+FRAMES:t+2*FRAMES]
                later=seq[:,:,t+2*FRAMES:t+3*FRAMES]
                predictions, d=optimize(h,y,ctx[1])
                reissued,_=trace.issue(model,follow_ctx,torch.cat([predictions[k] for k in ALL]).contiguous(),t+FRAMES)
                fit,held=masks(h)
                for lane,next_pred in zip(ALL,reissued.split(len(batch))):
                    current=predictions[lane]
                    cur=measurements(current,y)
                    nxt=measurements(next_pred,later)
                    e=(current-y).square()
                    error_held=e[:,:,held].mean((1,2))
                    error_fit=e[:,:,fit].mean((1,2))
                    shift_rms=d[lane].square().mean(AXES).sqrt()
                    c=centered(current)
                    w=centered(h)
                    level=(current.mean(2)-h.mean(2)).square().mean((1,2,3)).sqrt()
                    stats=torch.cat((cur,nxt,torch.stack((error_held,error_fit,shift_rms,level,
                                      c.square().mean(AXES),w.square().mean(AXES)),1)),1)
                    labels=("current_mse","current_four_frame_mse","next_mse","next_four_frame_mse",
                            "held_mse","fit_mse","shift_frames_rms","mean_change_rms","wave_energy","native_wave_energy")
                    for key,entry in zip(keys,stats.tolist()):
                        rows.append(dict(**key,t=t,arm=lane,**dict(zip(labels,entry))))
        expected=len(cases)*4*(200//FRAMES+len(PULSES)*len(ALL))
        assert trace.calls==expected
    data=pd.DataFrame(rows)
    path=R/f"{TAG}_{seed}_windows.csv.gz"
    data.to_csv(path,index=False)
    book=dict(seed=seed,checkpoint=digest,backbone=sha(CHECKPOINT),code=sha(Path(__file__)),
              cases=len(cases),sample_denoiser_calls=expected,iterations=STEPS,shift_bound=SHIFT,plane=TILES,
              arms=ALL,pulses=PULSES)
    (R/f"{TAG}_{seed}_budget.json").write_text(json.dumps(book,indent=2)+"\n")
    return data


def summarize(data):
    out=[]
    selectors=[("combined",data),*data.groupby("seed")]
    contrasts=[(lane,"native_release") for lane in ALL[1:]]+[
        ("warp","smooth"),("warp","amplitude"),("warp","tangent"),("moment_preserving","amplitude"),("warp","reverse")]
    key=("fit_mse","held_mse","current_mse","current_four_frame_mse","next_mse","next_four_frame_mse")
    for seed,fold in selectors:
        for t,x in [("all",fold),*fold.groupby("t")]:
            for metric in key:
                observed=x.groupby(["condition","file","arm"])[metric].mean().unstack("arm")
                for arm,control in contrasts:
                    v=(-observed).assign(field_energy=observed[control])
                    out.append(dict(seed=seed,window=t,metric=metric,arm=arm,control=control,
                                    **gain_difference(v,arm,control)))
    analysis=pd.DataFrame(out)
    analysis.to_csv(R/f"{TAG}_paired.csv",index=False)
    metrics=["shift_frames_rms","mean_change_rms","wave_energy","native_wave_energy"]
    conditions=data.groupby(["seed","condition","file","arm"])[metrics].mean().groupby(level=[0,1,3]).mean()
    conditions.to_csv(R/f"{TAG}_geometry.csv")
    print(analysis.query('seed=="combined" and window=="all" and metric in ["held_mse","next_mse"]')
          .round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("all","score","summary"))
    p.add_argument("--seeds",nargs="+",type=int,default=(42,7))
    args=p.parse_args()
    if args.task in ("all","score"):
        native,dev=Native(),Episodes("dipred","dev")
        audit()
        rows=[run(native,dev,seed) for seed in args.seeds]
    else:
        rows=[pd.read_csv(R/f"{TAG}_{seed}_windows.csv.gz") for seed in args.seeds]
    if args.task in ("all","summary"):
        summarize(pd.concat(rows,ignore_index=True))
