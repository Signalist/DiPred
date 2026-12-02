"""Separate time-constant errors from changes of the window mean along autonomous trajectories."""
import argparse

import numpy as np
import pandas as pd
import torch

from flow import Native
from .data import Episodes, ROOT
from .simple_res_dynamics import issue
from .simple_res_dynamics_score import model_for, score_path

TAG="simple_res_window_changes"


@torch.inference_mode()
def measure(native,dev,arm,seed):
    net,digest=model_for(arm,seed)
    reference=pd.read_csv(score_path(arm,seed)).set_index(["file","origin","t"])
    assert set(reference.weight_sha256)=={digest}
    rows=[]
    for case in dev.cases(400,"dev"):
        seq=dev.load([case],400)
        h,state=seq[:,:,:20].contiguous(),None
        means, waves, mses=[],[],[]
        for t in range(0,400,20):
            h,state=issue(net,native,h,arm,state)
            error=(h-seq[:,:,20+t:40+t]).double()
            m=error.mean(2)
            mse=error.square().mean()
            actual=reference.loc[(case["file"],case["start"],t),"mse"]
            assert np.isclose(float(mse),actual,rtol=2e-6,atol=1e-12)
            means.append(m)
            mses.append(mse)
            waves.append((error-m[:,:,None]).square().mean())
        for start,end in ((1,10),(8,10),(10,20)):
            e=torch.stack(means[start:end])
            fixed=e.mean(0)
            constant=fixed.square().mean()
            evolving=(e-fixed).square().mean()
            within=torch.stack(waves[start:end]).mean()
            total=torch.stack(mses[start:end]).mean()
            assert abs(float(total-constant-evolving-within))<1e-14
            # Includes the transition into the first evaluated window.
            changes=torch.stack(means[start-1:end]).diff(dim=0).square().mean()
            rows.append(dict(seed=seed,arm=arm,file=case["file"],condition=case["re"],origin=case["start"],
                             lo=start*20+1,hi=end*20,total=float(total),constant=float(constant),
                             evolving=float(evolving),within=float(within),change_mse=float(changes)))
    return rows


def summarize(d):
    key=["seed","file","condition","origin","lo","hi"]
    metrics=["total","constant","evolving","within","change_mse"]
    ref=d[d.arm=="simple"][key+metrics]
    out=[]
    for arm,part in d.groupby("arm"):
        z=part.merge(ref,on=key,suffixes=("","_ref"),validate="one_to_one")
        assert len(z)==len(ref)
        vals=metrics+[k+"_ref" for k in metrics]
        g=["seed","lo","hi"]
        by=z.groupby(g+["condition","file"])[vals].mean().groupby(g+["condition"]).mean()
        eq=by.groupby(g).mean().assign(condition="equal_Re").set_index("condition",append=True)
        s=pd.concat((by,eq)).reset_index()
        for k in metrics:
            s[k+"_pp"]=100*(s[k+"_ref"]-s[k])/s.total_ref
        out.append(s.assign(arm=arm))
    return pd.concat(out,ignore_index=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seeds",type=int,nargs="+",default=[42,7])
    args=parser.parse_args()
    native=Native();dev=Episodes("dipred","dev")
    rows=[]
    for seed in args.seeds:
        for arm in ("simple","difference","recurrent","instant"):
            rows.extend(measure(native,dev,arm,seed))
    d=pd.DataFrame(rows)
    d.to_csv(ROOT/"results"/(TAG+"_records.csv.gz"),index=False)
    s=summarize(d)
    s.to_csv(ROOT/"results"/(TAG+"_summary.csv"),index=False)
    print(s.query('lo==21 and hi==200 and condition=="equal_Re"')[["seed","arm","total_pp","constant_pp","evolving_pp","within_pp","change_mse_pp"]].to_string(index=False))
