"""Score the residual tracking model on its released histories and match its controls."""
import argparse
import copy
import json

import pandas as pd
import torch

from flow import Native, fields, records
from .conditional_window_score import timing_rows
from .data import Episodes
from .local_pulse_credit import Trajectory
from .parent_innovation_denoising_score import gain_difference
from .patch_coefficient_state import project
from .patch_tracking_model import ARMS, CHANGE_LAG, SignedLoss
from .reflected_residual_training import Reference
from .score_patch_coefficients import as_matrix
from .score_signed_field import PERIODS, evaluate
from .signed_field_recurrence import UNIT
from .train_patch_tracking import TAG,load,paths
from .train_signed_field import R, load as load_simple, partitions, paths as simple_paths

COMPARISONS=(("tracking_spatial","tracking_simple"),("tracking_spatial","simple"),
             ("tracking_spatial","tracking_independent"),("tracking_spatial","edited_independent"),
             ("tracking_spatial","edited_zero"),
             ("tracking_spatial","level_spatial"),("tracking_simple","simple"),
             ("level_spatial","simple"),("level_spatial","level_independent"),
             ("tracking_independent","level_independent"),("tracking_spatial","no_corrector"))
METRICS=("mse","within","mean_field","frame_difference","projected_lag4","lag4")


def tracking_metrics(basis):
    def metrics(p,raw,truth):
        residual=project(basis,as_matrix(truth-raw))
        released=project(basis,as_matrix(p-raw))
        error=released-residual
        def lag(x):
            return x[:,CHANGE_LAG:]-x[:,:-CHANGE_LAG]
        power=lambda x:x.square().mean((1,2,3))
        full=p-truth
        return dict(projected_lag4=power(lag(error)),projected_target=power(lag(residual)),
                    lag4=(full[:,:,CHANGE_LAG:]-full[:,:,:-CHANGE_LAG]).square().mean((1,2,3,4)))
    return metrics


def summarize(seeds,tag=TAG,comparisons=COMPARISONS):
    keys=["dataset","panel","file","condition","origin","t","arm"]
    arrays=[pd.read_csv(R/f"{tag}_{seed}_windows.csv.gz").set_index(keys).sort_index() for seed in seeds]
    assert all(arrays[0].index.equals(x.index) for x in arrays)
    data=(sum(d[list(METRICS)] for d in arrays)/len(arrays)).reset_index()
    out=[]
    for (dataset,panel),part in data.groupby(["dataset","panel"]):
        for lo,hi in PERIODS:
            view=part[(part.t>=lo-1)&(part.t<hi)]
            if view.empty or view.t.max()!=hi-20:
                continue
            for metric in METRICS:
                table=view.groupby(["condition","file","arm"])[metric].mean().unstack()
                values=table.groupby(level=0).mean().mean()
                for candidate,control in comparisons:
                    gain=gain_difference((-table).assign(field_energy=table[control]),candidate,control)
                    out.append(dict(dataset=dataset,panel=panel,lo=lo,hi=hi,metric=metric,arm=candidate,control=control,
                                    value=values[candidate],reference=values[control],seeds=len(seeds),**gain))
    table=pd.DataFrame(out)
    table.to_csv(R/(tag+"_"+"_".join(map(str,seeds))+"_paired.csv"),index=False)
    print(table.query('metric in ["mse","projected_lag4"] and panel=="paired400" and lo==21 and hi==200').round(5).to_string(index=False),flush=True)


def audit(native,model,example):
    h=example[:,:,:20].contiguous()
    with Trajectory(native) as trace:
        first,_=trace.issue(model,None,h,0)
        later,_=trace.issue(model,None,first,20)
        loss=SignedLoss()((later-example[:,:,40:60])/UNIT)
        grads=torch.autograd.grad(loss,(first,model.transport.weight,model.innovation.linear.weight))
        assert trace.calls==8 and all(g.norm().item()>0 for g in grads)
    with torch.no_grad():
        drive=torch.zeros((1,20,4,8,16),device="cuda")
        drive[:,1,0,4,8]=1.
        gates=torch.full_like(drive,.5)
        persistent=model.evolve(drive,gates,"spatial")
        current=model.evolve(drive,gates,"independent")
        # Both receive the same signed pulse. The next carry must add its own response.
        torch.testing.assert_close(persistent[:,:2],current[:,:2])
        difference=(persistent-current)[:,2].clone()
        difference[:,:,4,8]=0.
        neighbor=difference.norm().item()
        assert neighbor>0.
    return dict(late_grad_release=grads[0].norm().item(),late_grad_transition=grads[1].norm().item(),
                late_grad_innovation=grads[2].norm().item(),response_outside_immediate_patch=neighbor,
                two_window_denoiser_calls=trace.calls)


def run(seed):
    native=Native()
    _, held=partitions(Episodes("dipred","fit"))
    dev=Episodes("dipred","dev")
    nets,budget,timing={},{},{}
    for arm in (*ARMS,"simple"):
        loader,files=(load_simple,simple_paths) if arm=="simple" else (load,paths)
        model,ledger=loader(arm,seed)
        nets[arm],budget[arm]=model,ledger
        timing[arm]=(model,ledger["weight"],files(arm,seed)[0].stat().st_size)
    assert len({(v["schedule"],v["calls"],v["steps"]) for v in budget.values()})==1
    for update in ("independent","zero"):
        altered=copy.copy(nets["tracking_spatial"])
        altered.update=update
        nets["edited_"+update]=altered
    nets["no_corrector"]=Reference(None)
    metrics=tracking_metrics(nets["tracking_spatial"].basis)
    example=fields([dict(records("development")[0],start=0)],0,60)
    verification=audit(native,nets["tracking_spatial"],example)
    (R/f"{TAG}_{seed}_audit.json").write_text(json.dumps(dict(train=budget,verification=verification),indent=2)+"\n")
    data=[]
    for name,ds in (("source_selection",held),("development",dev)):
        panels=[("paired400",400)]
        if name=="development":
            panels.append(("long800",800))
        for panel,horizon in panels:
            cases=ds.cases(horizon,"dev")
            for arm,model in nets.items():
                d=evaluate(native,model,ds,cases,horizon,arm,extra_metrics=metrics)
                data.append(d.assign(dataset=name,panel=panel,seed=seed))
            print(name,panel,len(cases),flush=True)
    pd.concat(data,ignore_index=True).to_csv(R/f"{TAG}_{seed}_windows.csv.gz",index=False)
    summarize([seed])
    with torch.inference_mode():
        timing_rows(native,seed,timing,example[:,:,:20].contiguous()).to_csv(R/f"{TAG}_{seed}_runtime.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--summary",type=int,nargs="+")
    args=parser.parse_args()
    if args.summary:
        summarize(args.summary)
    else:
        run(args.seed)
