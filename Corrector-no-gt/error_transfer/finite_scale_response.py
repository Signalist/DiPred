"""Measure finite signed transfer between spatial scales on the actual DiPred feedback path."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .data import Episodes, ROOT, groups
from .full_residual_spatial_response import BANDS, SpatialBands
from .local_pulse_credit import Trajectory
from .matched_full_score import load
from .parent_innovation_denoising_score import gain_difference
from .phase_child_observer import keys

TAG = "finite_scale_response"
R = ROOT/"results"
FRAMES = 20
PULSES = (20,80,160)
BATCH = 4
BRANCH_BATCH = 6
DOSE = .04
AXES = (1,2,3,4)
ALL_BANDS = ("all", *BANDS)
SIGNS = ((1,1),(1,-1),(-1,1),(-1,-1))
MODES = ["zero", *(f"truth:{band}:{sign:+d}" for band in BANDS for sign in (1,-1)),
         *(f"issued:{band}:{sign:+d}" for band in BANDS[:2] for sign in (1,-1)),
         *(f"joint:{left:+d}:{right:+d}" for left,right in SIGNS)]


def wave(field):
    return field-field.mean(2,keepdim=True)


def spectrum(split, field):
    return split.y@field.double()@split.x.T


def energy(split, field):
    coefficients = spectrum(split, field).square()
    return torch.stack([coefficients.mean(AXES), *((coefficients*mask).mean(AXES) for mask in split.masks)],1)


def temporally_local(field):
    tail = wave(field[:, :, FRAMES//2:])
    return torch.cat((torch.zeros_like(tail),tail),2)


def normalize(field, unit):
    rms = field.square().mean(AXES,keepdim=True).sqrt()
    return field*torch.where(rms>1.e-12, DOSE*unit/rms.clamp_min(1.e-12),0.)


def perturbations(split, remaining, applied, unit):
    actual = split.split(temporally_local(remaining))
    known = split.split(temporally_local(applied))
    first = [normalize(actual[name],unit) for name in BANDS]
    second = [normalize(known[name],unit) for name in BANDS[:2]]
    fields = [torch.zeros_like(remaining), *(sign*value for value in (*first,*second) for sign in (1,-1)),
              *(sa*first[0]+sb*first[1] for sa,sb in SIGNS)]
    rms = torch.stack([p.square().mean(AXES).sqrt() for p in fields],1)/unit.flatten()[:,None]
    expected = rms.new_tensor([0.]+[DOSE]*12+[np.sqrt(2)*DOSE]*4)[None].expand_as(rms)
    torch.testing.assert_close(rms,expected,atol=1.e-7,rtol=5.e-6)
    cross = (first[0]*first[1]).mean(AXES)/(unit.flatten().square())
    assert cross.abs().max().item()<1.e-9
    return torch.stack(fields), rms


@torch.inference_mode()
def collect(native, model, data, role, seed):
    cases = keys(data, role, seed)
    if role=="fit":
        cases = cases[::2]
    split = SpatialBands(32,64,"cuda")
    rows, odd_rows, mix_rows = [], [], []
    with Trajectory(native) as trace:
        for batch in groups(cases,BATCH):
            n = len(batch)
            seq = data.load(batch,200)
            prefix = seq[:, :, :FRAMES].contiguous()
            ctx = model.prepare(prefix)
            unit = ctx[1]
            h = prefix
            expanded = {w: model.prepare(prefix.repeat(w,1,1,1,1)) for w in {BRANCH_BATCH,len(MODES)%BRANCH_BATCH}}
            for t in range(0,200,FRAMES):
                p, raw = trace.issue(model,ctx,h,t)
                if t in PULSES:
                    true_now = seq[:, :, t+FRAMES:t+2*FRAMES]
                    true_next = seq[:, :, t+2*FRAMES:t+3*FRAMES]
                    shifts,rms = perturbations(split,true_now-p,p-raw,unit)
                    next_output = []
                    for subset in shifts.split(BRANCH_BATCH):
                        parent = (p.unsqueeze(0)+subset).flatten(0,1).contiguous()
                        issued,_ = trace.issue(model,expanded[len(subset)],parent,t+FRAMES)
                        next_output.append(issued.unflatten(0,(len(subset),n)))
                    child = torch.cat(next_output)
                    current_errors = p.unsqueeze(0)+shifts-true_now
                    errors = child-true_next
                    effect = child-child[0]
                    identity = [dict(role=role,seed=seed,file=r["file"],condition=r["re"],origin=r["start"],t=t) for r in batch]
                    for j,name in enumerate(MODES):
                        m = torch.stack((energy(split,current_errors[j]), energy(split,errors[j]),
                                         energy(split,effect[j]),energy(split,wave(errors[j]))),2).tolist()
                        for key, stats, strength in zip(identity,m,rms[:,j].tolist()):
                            for band,values in zip(ALL_BANDS,stats):
                                rows.append(dict(**key,mode=name,band=band,parent_dose=strength,
                                                 current_mse=values[0],next_mse=values[1],child_energy=values[2],next_wave_mse=values[3]))
                    for j in range(1,13,2):
                        method, in_band,_ = MODES[j].split(":")
                        odd = .5*(child[j]-child[j+1])
                        even = .5*(child[j]+child[j+1])-child[0]
                        coeffs = spectrum(split,odd)*spectrum(split,true_next-child[0])
                        dots = torch.stack([coeffs.mean(AXES),*((coeffs*mask).mean(AXES) for mask in split.masks)],1)
                        measures = torch.stack((energy(split,odd),energy(split,even),dots),2).tolist()
                        for key, values in zip(identity,measures):
                            for band,detail in zip(ALL_BANDS,values):
                                odd_rows.append(dict(**key,method=method,input_band=in_band,output_band=band,
                                                     odd_energy=detail[0],even_energy=detail[1],residual_dot=detail[2]))
                    mixed = .25*(child[-4]-child[-3]-child[-2]+child[-1])
                    additive = child[-4]-(child[1]+child[3]-child[0])
                    quantities = torch.stack((energy(split,mixed),energy(split,additive),energy(split,effect[-4])),2).tolist()
                    for key, values in zip(identity,quantities):
                        for band,detail in zip(ALL_BANDS,values):
                            mix_rows.append(dict(**key,band=band,mixed_energy=detail[0],plus_plus_defect=detail[1],
                                                 plus_plus_transfer=detail[2]))
                h = p
        assert trace.calls==len(cases)*4*(10+len(PULSES)*len(MODES))
    return tuple(pd.DataFrame(x) for x in (rows,odd_rows,mix_rows)),dict(cases=len(cases),sample_denoiser_calls=trace.calls)


def re_average(frame, keys, columns):
    return frame.groupby([*keys,"condition","file"])[columns].mean().groupby(level=list(range(len(keys)+1))).mean().groupby(
        level=list(range(len(keys)))).mean()


def summarize(seed, rows, odd, mixes):
    summary = []
    for (role, band), part in rows.groupby(["split","band"]):
        for t, window in [("all",part),*part.groupby("t")]:
            for metric in ("next_mse","next_wave_mse"):
                v = window.groupby(["condition","file","mode"])[metric].mean().unstack("mode")
                for action in MODES[1:]:
                    paired = gain_difference((-v).assign(field_energy=v.zero),action,"zero")
                    summary.append(dict(seed=seed,split=role,output_band=band,t=t,metric=metric,mode=action,**paired))
    table = pd.DataFrame(summary)
    table.to_csv(R/f"{TAG}_{seed}_paired.csv",index=False)
    transfer = re_average(odd,["split","method","input_band","output_band"],["odd_energy","even_energy","residual_dot"])
    totals = transfer.xs("all",level="output_band").odd_energy.rename("total_odd_energy")
    transfer = transfer.join(totals)
    transfer["odd_energy_share_pct"] = 100*transfer.odd_energy/transfer.total_odd_energy
    transfer["even_over_odd_rms"] = (transfer.even_energy/transfer.odd_energy)**.5
    transfer.to_csv(R/f"{TAG}_{seed}_transfer.csv")
    nonlinear = re_average(mixes,["split","band"],["mixed_energy","plus_plus_defect","plus_plus_transfer"])
    nonlinear["mixed_rms_fraction"] = (nonlinear.mixed_energy/nonlinear.plus_plus_transfer)**.5
    nonlinear["additivity_error_rms_fraction"] = (nonlinear.plus_plus_defect/nonlinear.plus_plus_transfer)**.5
    nonlinear.to_csv(R/f"{TAG}_{seed}_nonlinear.csv")
    print(table.query('output_band=="all" and t=="all" and metric=="next_mse"').round(6).to_string(index=False),flush=True)
    print(transfer.xs(("dev","truth"),level=("split","method")).odd_energy_share_pct.unstack().round(2).to_string(),flush=True)
    print(nonlinear.round(6).to_string(),flush=True)


def run(seed):
    native = Native()
    model, digest, _ = load(native,"independent",seed)
    source = Episodes("dipred","fit")
    re = sorted({r["re"] for r in source.rows})
    held = [float(re[i]) for i in (1,4,7)]
    source_buf, a = collect(native,model,source,"fit",seed)
    print("source finite replays",a,flush=True)
    dev_buf, b = collect(native,model,Episodes("dipred","dev"),"dev",seed)
    series = []
    for name, first, second in zip(("windows","odd","mixed"),source_buf,dev_buf):
        total = pd.concat((first,second),ignore_index=True)
        total["split"] = np.where(total.role.eq("dev"),"dev",np.where(total.condition.isin(held),"held_re","fit"))
        total.to_csv(R/f"{TAG}_{seed}_{name}.csv.gz",index=False)
        series.append(total)
    metadata = dict(seed=seed,held_re=held,dose=DOSE,modes=MODES,pulses=PULSES,reference=digest,code=sha(Path(__file__)),
                    native=sha(CHECKPOINT),fit=a,dev=b)
    (R/f"{TAG}_{seed}_budget.json").write_text(json.dumps(metadata,indent=2)+"\n")
    summarize(seed,*series)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    args = parser.parse_args()
    run(args.seed)
