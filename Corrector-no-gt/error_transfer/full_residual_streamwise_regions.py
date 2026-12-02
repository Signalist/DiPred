"""Localize the influence of past errors in three streamwise regions on a frozen source trajectory."""
import json
import numpy as np
import pandas as pd
import torch

from .data import Episodes, ROOT, groups
from .full_residual_matched_age import predict_without_source_donors
from .full_residual_native_tangent import linearized, wave
from .full_residual_spatial_response import load_readouts
from .single_diffusion import SingleDiffusion
from .single_forecast import Forecast
from .stacked_transport import IssuedDraw
from wake_audit.evaluate import configure


REGIONS = {"upstream":slice(0,21), "interior":slice(21,43), "downstream":slice(43,64)}
METRICS = ["mse","base_mse","kept_mse","dropped_mse","full_mse","credit","parent_energy","total_parent_energy"]


@torch.inference_mode()
def collect(model, draw, data, weights, seed):
    regimes = sorted({case["re"] for case in data.rows})
    rows = []
    sampler = SingleDiffusion(draw.native)
    max_difference = 0.
    max_replay = 0.
    for batch in groups(data.cases(200,"fit",seed),4):
        assert len({r["file"] for r in batch}) == 1
        seq = data.load(batch,100)
        x = seq[:,:,:20].contiguous()
        fold = regimes.index(batch[0]["re"])%5
        snapshots = []
        def capture(t,h,p):
            assert torch.equal(h, snapshots[-1][2] if snapshots else x)
            snapshots.append((h, draw.field, p))
        predict_without_source_donors(model,x,5,batch,capture)
        for j in (1,4):
            h,b,p = snapshots[j]
            t = 20*j
            parent = wave((seq[:,:,t:t+20]-h)[:,:,10:])
            error = (seq[:,:,t+20:t+40]-p).double()
            local = torch.cat([wave(v).flatten(1,2) for v in (p,b)],1).flatten(2).double()
            w = weights[seed,t,fold]
            base = (w[:,:80]@local).reshape_as(error)
            remainder = error-base
            def propagate(part):
                direction = torch.cat((torch.zeros_like(part),part),2)
                primal, tangent = linearized(sampler.draw,h,direction)
                nonlocal max_replay
                max_replay = max(max_replay,float((primal-b).abs().max()))
                return (w[:,80:]@wave(tangent).flatten(1,2).flatten(2).double()).reshape_as(error)
            pieces = []
            for section in REGIONS.values():
                part = torch.zeros_like(parent)
                part[...,section] = parent[...,section]
                pieces.append(propagate(part))
            total = sum(pieces)
            independent = propagate(parent)
            max_difference = max(max_difference,float((independent-total).abs().max()))
            full_error = remainder-total
            credits = []
            for (name, section),field in zip(REGIONS.items(),pieces):
                credit = field*(2*remainder-total)
                credits.append(credit)
                for dest,sl in {"all":slice(None),**REGIONS}.items():
                    def power(v):
                        return v[...,sl].square().mean((1,2,3,4))
                    parent_power = parent.double().square().mean((1,2,3,4))
                    local_parent = parent[...,section].double().square().sum((1,2,3,4))/parent[0].numel()
                    values = torch.stack((power(error),power(remainder),power(remainder-field),
                                          power(full_error+field),power(full_error),
                                          credit[...,sl].mean((1,2,3,4)),local_parent,parent_power),1)
                    for r,v in zip(batch,values.tolist()):
                        rows.append(dict(seed=seed,window=j+1,file=r["file"],origin=r["start"],condition=r["re"],
                                         input=name,output=dest,**dict(zip(METRICS,v))))
            torch.testing.assert_close(sum(credits),remainder.square()-full_error.square(),rtol=1e-8,atol=1e-11)
    assert max_replay < 5e-6 and max_difference < 5e-6
    return rows,dict(max_replay=max_replay,max_additivity=max_difference)


def summarize(d):
    keys=["seed","window","input","output"]
    re=d.groupby(keys+["condition","file"])[METRICS].mean().groupby(keys+["condition"]).mean()
    eq=re.groupby(keys).mean().assign(condition="equal_Re").set_index("condition",append=True)
    s=pd.concat((re,eq)).reset_index()
    for key in ("base","kept","dropped","full"):
        s[key+"_gain_pct"]=100*(1-s[key+"_mse"]/s.mse)
    s["credit_pct"]=100*s.credit/s.mse
    s["energy_pct"]=100*s.parent_energy/s.total_parent_energy
    return s


if __name__=="__main__":
    configure("cuda")
    data=Episodes("dipred","fit")
    assert min(float(a[0].mean()) for a in data.arrays.values())>0
    model=Forecast()
    draw=IssuedDraw(model.gain.path.native.native)
    model.gain.path.native=draw
    weights=load_readouts()
    records,audit=[],{}
    for seed in (42,7):
        rows,audit[seed]=collect(model,draw,data,weights,seed)
        records.extend(rows)
        print("completed",seed,flush=True)
    d=pd.DataFrame(records)
    root=ROOT/"results"
    d.to_csv(root/"full_residual_streamwise_region_records.csv.gz",index=False)
    s=summarize(d)
    s.to_csv(root/"full_residual_streamwise_region_summary.csv",index=False)
    (root/"full_residual_streamwise_region_audit.json").write_text(json.dumps(dict(
        numerical=audit,source_files=len(data.rows),source_episodes=2*len(data.cases(200,"fit",42)),
        windows_per_reference=5,offline_derivatives_per_episode=8,
        columns={k:[v.start,v.stop] for k,v in REGIONS.items()}),indent=2)+"\n")
    print(s.query('condition=="equal_Re" and output=="all"')[[
        "seed","window","input","energy_pct","kept_gain_pct","dropped_gain_pct","credit_pct"]].round(3).to_string(index=False))
