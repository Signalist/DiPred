"""Distinguish moving-coordinate residual innovation from whole-window shifting."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired
from carrier_probe import advect
from episode_data import Support
from fit_material import base_key, inputs, model_from, output, set_device
from frozen_inputs import load_activity, load_registered
from history_basis import XOnlyCenter
from kinematics_data import digest
from material import ANCHOR, HERE, OUT
from projected_phase import short_issues
from readout_data import VALID

ARMS=("native_material","native_parallel","native_fixed","history_material","wrong_time","motion_context")
LINES=("state_reset","no_state_transport")
PARTS=("full","window_mean","demeaned","material_lag1","material_lag4")


def average(v):
    return v.flatten(1).mean(1)


def grade(d,e):
    mse=average((d-e).square())
    zero=average(e.square())
    energy=average(d.square())
    dot=average(d*e)
    return torch.stack((mse,zero,energy,dot),dim=1)


def parts(d,e,geom):
    full=grade(d,e)
    dc,ec=(v.mean(2,keepdim=True) for v in (d,e))
    mean=grade(dc,ec)
    motion=grade(d-dc,e-ec)
    assert torch.allclose(full,mean+motion,rtol=2e-5,atol=2e-9)
    yield "full",full
    yield "window_mean",mean
    yield "demeaned",motion
    field=geom[:,:,None].expand(-1,-1,20,-1,-1)
    for lag in (1,4):
        dv,ev=(v[:,:,lag:]-advect(v[:,:,:-lag],field,lag) for v in (d,e))
        yield f"material_lag{lag}",grade(dv,ev)


@torch.inference_mode()
def measure(pools,indexes,models):
    traces=[]
    for data,index in zip(pools,indexes):
        for start in range(0,len(index),10):
            ix=np.arange(start,min(start+10,len(index)))
            e=(data["y"][ix]-data[ANCHOR][ix]).double()
            tags=index.iloc[ix].to_dict("records")
            basic=inputs(data,ix,"native_material")
            geom=basic[2].double()
            for model_arm in (*ARMS,*LINES,"anchor"):
                if model_arm=="anchor":
                    delta=torch.zeros_like(e)
                elif model_arm in LINES:
                    use="native_parallel" if model_arm=="state_reset" else "native_fixed"
                    delta=output(models["native_material"],basic,use)[0].double()
                else:
                    delta=output(models[model_arm],inputs(data,ix,model_arm),model_arm)[0].double()
                    assert base_key(model_arm)==ANCHOR
                for part,values in parts(delta,e,geom):
                    assert torch.allclose(values[:,1]-values[:,0],2*values[:,3]-values[:,2],
                                          atol=2e-10,rtol=2e-5)
                    scores=values.cpu().tolist()
                    traces.extend(dict(row,arm=model_arm,part=part,mse=score[0],fixed_mse=score[1],
                                       energy=score[2],dot=score[3]) for row,score in zip(tags,scores))
    return pd.DataFrame(traces)


def compare(raw,path):
    values=["mse","fixed_mse","energy","dot"]
    by=["panel","domain","stratum","part","role","rate","file","arm"]
    files=raw.groupby(by)[values].mean().reset_index()
    files.to_csv(path/"material_files.csv.gz",index=False)
    all_=[]
    for labels,g in files.groupby(by[:4]):
        for ref in ("anchor","native_parallel","native_fixed","history_material","wrong_time","motion_context",*LINES):
            evidence=paired(g[g.arm.isin(("native_material",ref))],"mse","arm","native_material",ref)
            if evidence:
                all_.append(dict(zip(by[:4],labels),reference=ref,**evidence))
    pd.DataFrame(all_).to_csv(path/"material_pairs.csv",index=False)


def main(args):
    set_device()
    root=args.root/str(args.seed)
    receipt=json.loads((root/"receipt.json").read_text())
    steps=str(receipt["checkpoints"][-1])
    models={}
    for arm in ARMS:
        file=root/f"{arm}_{steps}.pt"
        assert digest(file)==receipt["training"][arm]["weights"][steps]
        models[arm]=model_from(file)
    helper=Support()
    canonical,ic,source=load_registered(VALID,XOnlyCenter(),helper)
    activity,ia,second=load_activity("development")
    for panel,data,index in (("canonical",canonical,ic),("activity",activity,ia)):
        data["support"]=torch.cat([short_issues(x.contiguous(),helper) for x in data["x"].split(24)])
        index["panel"]=panel
        if panel=="canonical":
            index["stratum"]="canonical"
    df=measure((canonical,activity),(ic,ia),models)
    df.to_csv(root/"material_windows.csv.gz",index=False)
    compare(df,root)
    record=dict(code=digest(Path(__file__)),original_model=receipt["model"],weights_steps=steps,
                canonical_source=source,activity_source=second,raw_records=len(df),
                same_weight_interventions_only_diagnostic=list(LINES),added_native_calls=0)
    (root/"material_receipt.json").write_text(json.dumps(record,indent=2)+"\n")
    print("Measured output correction relative to true material innovations, and exact energy decomposition.",
          len(df),"real recovery rows.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=OUT)
    p.add_argument("--seed",type=int,default=42)
    main(p.parse_args())
