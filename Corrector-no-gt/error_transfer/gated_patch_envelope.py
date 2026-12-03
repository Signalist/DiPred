"""Measure how much measured patch residual lies outside the gated coefficient range."""
import argparse
import json

import pandas as pd
import torch

from flow import Native
from .data import Episodes,groups
from .frozen_moving_patch_external import Archive
from .local_pulse_credit import Trajectory
from .patch_coefficient_state import project
from .score_patch_coefficients import as_matrix
from .signed_field_recurrence import UNIT
from .train_gated_patch import load
from .train_signed_field import R

TAG="gated_patch_envelope"


@torch.inference_mode()
def run(native,model,ds,cases,batch_size):
    rows=[]
    with Trajectory(native) as trace:
        for batch in groups(cases,batch_size):
            sequence=ds.load(batch,200)
            history=sequence[:,:,:20].contiguous()
            for t in range(0,200,20):
                trace.stages.clear()
                raw=native(history)
                assert trace.stages==[99,66,33,0]
                h,b=((v-native.mean)/native.std for v in (history,raw))
                corrected,coefficients,drivers=model.parts(h,b)
                target=sequence[:,:,t+20:t+40]-raw
                reference=project(model.basis,as_matrix(target/UNIT)).reshape_as(coefficients)
                ceiling=drivers[:,0:1,:4].abs().clamp_min(1.)
                assert (coefficients.abs()<=ceiling+2.e-6).all()
                for label,leads in (("early",slice(1,5)),("tail",slice(15,None))):
                    expected=reference[:,leads]
                    observed=coefficients[:,leads]
                    uncovered=(expected.abs()-ceiling).clamp_min(0.)
                    powers=lambda val:val.square().mean((1,2,3,4))
                    positive=(expected.abs()>ceiling).float().mean((1,2,3,4))
                    result=torch.stack((powers(expected),powers(uncovered),powers(expected-observed),positive),1)
                    for row,data in zip(batch,result.tolist()):
                        rows.append(dict(file=row["file"],condition=row["re"],origin=row["start"],t=t,phase=label,
                                         **dict(zip(("energy","unreachable","actual","fraction"),data))))
                history=(raw+UNIT*corrected).contiguous()
    assert trace.calls==len(cases)*40
    return pd.DataFrame(rows),trace.calls


def main(seeds):
    native=Native()
    dev=Episodes("dipred","dev")
    archive=Archive()
    all_rows=[]
    for seed in seeds:
        model,ledger=load("spatial",seed)
        budget={}
        for name,ds,cases,batch in (
            ("development",dev,dev.cases(200,"dev"),4),
            ("external",archive,archive.rows,1),
        ):
            stats,budget[name]=run(native,model,ds,cases,batch)
            all_rows.append(stats.assign(dataset=name,seed=seed))
        (R/f"{TAG}_{seed}_audit.json").write_text(json.dumps(dict(weights=ledger["weight"],calls=budget),indent=2)+"\n")
    frame=pd.concat(all_rows,ignore_index=True)
    stem=TAG+"_"+"_".join(map(str,seeds))
    frame.to_csv(R/(stem+"_windows.csv.gz"),index=False)
    values=["energy","unreachable","actual","fraction"]
    stats=frame.query('t>=20').groupby(["dataset","phase","condition","file"])[values].mean().groupby(
        level=[0,1,2]).mean().groupby(level=[0,1]).mean()
    stats["unreachable_energy_pct"]=100*stats.unreachable/stats.energy
    stats["actual_error_pct"]=100*stats.actual/stats.energy
    stats.to_csv(R/(stem+"_summary.csv"))
    print(stats.round(4).to_string(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",type=int,nargs="+",default=(42,7))
    main(parser.parse_args().seeds)
