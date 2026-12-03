"""Isolate carried signed coefficients from hidden channels on one fixed legal history."""
import argparse
import json

import pandas as pd
import torch

from flow import Native
from .data import Episodes,groups
from .local_pulse_credit import Trajectory
from .parent_innovation_denoising_score import gain_difference
from .patch_coefficient_state import RANK,unpatch
from .signed_field_recurrence import UNIT
from .train_gated_patch import load
from .train_signed_field import R,partitions

TAG="gated_patch_channel_effects"
ACTIONS=("signed_restart","hidden_restart","both_restart")


def changed(model,drivers,action):
    previous=drivers[:,0]
    projections=[previous[:,:RANK]]
    for current in drivers[:,1:].unbind(dim=1):
        if action=="signed_restart":
            donor=torch.cat((current[:,:RANK],previous[:,RANK:]),dim=1)
        elif action=="hidden_restart":
            donor=torch.cat((previous[:,:RANK],current[:,RANK:]),dim=1)
        elif action=="both_restart":
            donor=current
        else:
            raise ValueError(action)
        previous=model.cell(current,donor,"spatial")
        projections.append(previous[:,:RANK])
    return torch.stack(projections,dim=1)


def expanded(basis,coefficients):
    n,t,c,h,w=coefficients.shape
    patches=(basis@coefficients.flatten(-2)).reshape(n*t,-1,h,w)
    field=unpatch(patches)
    return field.unflatten(0,(n,t)).transpose(1,2)


@torch.inference_mode()
def compare(native,model,dataset,cases):
    rows=[]
    with Trajectory(native) as trace:
        for batch in groups(cases,4):
            truth=dataset.load(batch,200)
            history=truth[:,:,:20].contiguous()
            for t in range(0,200,20):
                trace.stages.clear()
                raw=native(history)
                assert trace.stages==[99,66,33,0]
                h,b=((v-native.mean)/native.std for v in (history,raw))
                residual,coefficients,drivers=model.parts(h,b)
                published=raw+UNIT*residual
                target=truth[:,:,t+20:t+40]
                variants={"standard":published}
                for action in ACTIONS:
                    alternative=changed(model,drivers,action)
                    variants[action]=published+UNIT*expanded(model.basis,alternative-coefficients)
                check=model.coefficient_sequence(drivers,"instant")
                torch.testing.assert_close(alternative,check)
                for arm,value in variants.items():
                    error=value-target
                    e=error.flatten(1)
                    within=(error-error.mean(2,keepdim=True)).flatten(1)
                    change=(error[:,:,4:]-error[:,:,:-4]).flatten(1)
                    impact=(value-published).flatten(1)
                    data=torch.stack([x.square().mean(1) for x in (e,within,change,impact)],1).tolist()
                    for case,metrics in zip(batch,data):
                        rows.append(dict(file=case["file"],condition=case["re"],origin=case["start"],t=t,arm=arm,
                                         **dict(zip(("mse","within","lag4","output_delta"),metrics))))
                history=published.contiguous()
    assert trace.calls==len(cases)*40
    return pd.DataFrame(rows),trace.calls


def main(seeds):
    native=Native()
    _,held=partitions(Episodes("dipred","fit"))
    dev=Episodes("dipred","dev")
    all_rows=[]
    for seed in seeds:
        model,ledger=load("spatial",seed)
        counts={}
        for name,ds in (("source_selection",held),("development",dev)):
            obs,counts[name]=compare(native,model,ds,ds.cases(200,"dev"))
            all_rows.append(obs.assign(dataset=name,seed=seed))
        (R/f"{TAG}_{seed}_audit.json").write_text(json.dumps(dict(weights=ledger["weight"],calls=counts),indent=2)+"\n")
    frame=pd.concat(all_rows,ignore_index=True)
    suffix="_".join(map(str,seeds))
    frame.to_csv(R/f"{TAG}_{suffix}_windows.csv.gz",index=False)
    output=[]
    for scope,data in frame.query('t>=20').groupby("dataset"):
        for metric in ("mse","within","lag4"):
            estimates=data.groupby(["condition","file","arm"])[metric].mean().unstack()
            for control in ACTIONS:
                effect=gain_difference((-estimates).assign(field_energy=estimates[control]),"standard",control)
                output.append(dict(scope=scope,metric=metric,control=control,**effect))
    results=pd.DataFrame(output)
    results.to_csv(R/f"{TAG}_{suffix}_paired.csv",index=False)
    print(results.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",type=int,nargs="+",default=(42,7))
    main(parser.parse_args().seeds)
