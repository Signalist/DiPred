"""Measure the contribution of hindcast magnitude and recurrence in the motion control."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired,render
from cylinder_data import BASE, HERE, ID, read
from credit_cut import train_cut
from fit_cylinder_state import OUT, SNAPSHOTS, features, normalization, predict, restore, schedule, train_model, verify_clock
from fit_material import METRICS, set_device
from kinematics_data import digest
from physical_metrics import rows
from projected_phase import CUTS
from sequence_model import differences, low, synthesize

RESULTS=HERE/"motion"
SEEDS=(42,7,109)
CONTROLS={"motion_only":"native_k4","motion_parallel":"parallel","motion_cut_credit":"motion_support"}
NAMES=("motion_support","motion_only","motion_parallel","motion_cut_credit","motion_reset","native_k4","shifted_hindcast",
       "history_query","history_only","parallel","native_k1")
LABELS=dict(native="Native",spatial_midpoint="Frozen spatial midpoint",motion_support="Motion with error norm",
            motion_only="Motion only",motion_parallel="Matched motion parallel",motion_reset="Same-weight reset",
            motion_cut_credit="Motion with detached state",
            native_k4="Four-state signed hindcast",history_only="Zero-Native state")


def motion(x):
    q = low(x)
    return torch.cat([differences(q[:,:,cut:cut+4],q[:,:,cut-1:cut]) for cut in CUTS],dim=2)


def fit_magnitude(bank,index):
    actual = low(bank["hindcast"]).square().mean((1,2,3,4)).cpu().numpy()
    plain = motion(bank["x"]).square().mean((1,2,3,4)).cpu().numpy()
    means = index.assign(actual=actual,plain=plain).groupby(["rate","file"])[["actual","plain"]].mean()
    ratios = means.groupby(level="rate").mean()
    return np.sqrt(ratios.actual/ratios.plain.clip(lower=1e-16)).to_dict()


def transformed(bank,index,mode,multipliers):
    if mode=="motion_cut_credit":
        return bank
    direction = motion(bank["x"])
    if mode=="motion_only":
        coeff = torch.as_tensor(index.rate.map(multipliers).to_numpy(),device=direction.device,dtype=direction.dtype)
        matched = direction*coeff[:,None,None,None,None]
    else:
        e = low(bank["hindcast"])
        magnitude = e.square().sum(1,keepdim=True).sqrt()
        matched = direction*magnitude/direction.square().sum(1,keepdim=True).clamp_min(1e-20).sqrt()
    return dict(bank,hindcast=synthesize(matched))


def pairs(whole,name):
    lines = []
    metrics=("mse","first","early5","late5","dynamic","lag1","lag4") if name=="whole" else ("mse",)
    if name=="whole":
        whole = whole.assign(first=whole.mse.where(whole.lead.eq(1)),early5=whole.mse.where(whole.lead.le(5)),
                            late5=whole.mse.where(whole.lead.ge(16)))
    keys = ["panel","rate","checkpoint","role","domain","file","arm","seed"]
    f = whole.groupby(keys)[list(metrics)].mean().reset_index()
    pooled = f.groupby(keys[:-1])[list(metrics)].mean().reset_index()
    tests = ("motion_support","motion_only","native_k4","native_k1")
    comparisons = ("spatial_midpoint","spatial_history","motion_support","motion_only","motion_parallel","motion_cut_credit",
                   "motion_reset","native_k4","native_k1","parallel","shifted_hindcast","history_query","history_only")
    for (panel,rate,step),p in pooled.groupby(keys[:3]):
        for arm in tests:
            for ref in comparisons:
                if arm==ref:
                    continue
                for metric in metrics:
                    scope = p[p.arm.isin((arm,ref))]
                    ans = paired(scope,metric,"arm",arm,ref)
                    summary = scope.groupby("arm")[metric].mean()
                    lines.append(dict(panel=panel,rate=rate,checkpoint=step,scope=name,
                                      arm=arm,reference=ref,metric=metric,absolute=summary[arm],
                                      ref_absolute=summary[ref],**ans))
    return f,lines


def report(raw):
    raw.to_csv(RESULTS/"physical_leads.csv.gz",index=False)
    key=[*ID,"seed","checkpoint","arm"]
    assert not raw.duplicated([*key,"lead"]).any()
    assert raw.groupby(key).lead.nunique().eq(20).all()
    f,main = pairs(raw,"whole")
    f.to_csv(RESULTS/"files_by_seed.csv",index=False)
    clock = raw[(raw.rate.eq(1)&raw.lead.mod(2).eq(0))|(raw.rate.eq(2)&raw.lead.le(10))].copy()
    clock["common_lead"] = np.where(clock.rate.eq(1),clock.lead//2,clock.lead)
    _,extra = pairs(clock,"common_clock")
    pd.DataFrame(main+extra).to_csv(RESULTS/"paired.csv",index=False)
    curve = raw.groupby(["panel","rate","checkpoint","seed","file","arm","lead"]).mse.mean()
    curve = curve.groupby(level=["panel","rate","checkpoint","arm","lead"]).mean().reset_index()
    curve.to_csv(RESULTS/"curves.csv",index=False)
    for (panel,rate),z in curve[curve.checkpoint.eq(SNAPSHOTS[-1])].groupby(["panel","rate"]):
        grid=z.pivot(index="lead",columns="arm",values="mse")
        assert list(grid.index)==list(range(1,21))
        render(grid,LABELS,RESULTS/f"{panel}_rate{rate}")
    return len(clock)


def main():
    set_device()
    RESULTS.mkdir(exist_ok=True)
    panels=list(read())
    _,train,index=panels[0]
    magnitude=fit_magnitude(train,index)
    _,scales=normalization(train,index)
    data_stamp={}
    for mode in CONTROLS:
        augmented=transformed(train,index,mode,magnitude)
        if mode=="motion_parallel":
            part={k:v[:3] for k,v in train.items()}
            fake={k:v[:3] for k,v in augmented.items()}
            a=features(part,index.iloc[:3],"motion_support")
            b=features(fake,index.iloc[:3],"parallel")
            assert all(torch.allclose(f,g,atol=1e-6,rtol=2e-6) for f,g in zip(a,b))
        data_stamp[mode]={}
        for seed in SEEDS:
            folder=RESULTS/mode/str(seed)
            folder.mkdir(parents=True,exist_ok=True)
            original=json.loads((OUT/str(seed)/"receipt.json").read_text())
            sequence=schedule(index,seed,SNAPSHOTS[-1])
            if mode=="motion_cut_credit":
                saved=train_cut(augmented,index,sequence,seed,scales,folder)
            else:
                saved=train_model(augmented,index,CONTROLS[mode],sequence,seed,scales,folder)
            assert saved["params"]==original["heads"]["motion_support"]["params"]
            data_stamp[mode][str(seed)]=saved
    scores=[]
    for seed in SEEDS:
        root=OUT/str(seed)
        receipt=json.loads((root/"receipt.json").read_text())
        originals=pd.read_csv(root/"physical_leads.csv.gz")
        known = originals[originals.arm.isin((*NAMES,"spatial_midpoint","spatial_history","native","simple_refit"))]
        scores.append(known.assign(seed=seed))
        generated=[]
        for panel,bank,index in panels[1:]:
            verify_clock(index,bank)
            for at in SNAPSHOTS:
                for mode,model_arm in (*CONTROLS.items(),("motion_reset","parallel")):
                    if mode=="motion_reset":
                        model = restore("motion_support",at,root,receipt)
                    else:
                        model = restore(model_arm,at,RESULTS/mode/str(seed),
                                        {"heads":{model_arm:data_stamp[mode][str(seed)]}})
                    augmented=transformed(bank,index,mode,magnitude)
                    value=predict(model,augmented,index,model_arm)
                    raw=rows(index[list(ID)].to_dict("records"),mode,value,bank["y"],bank[BASE])
                    generated.extend(dict(row,checkpoint=at,seed=seed) for row in raw)
        scores.append(pd.DataFrame(generated))
    table=pd.concat(scores,ignore_index=True)
    clock=report(table)
    proof=dict(code=digest(Path(__file__)),credit_cut=digest(HERE/"credit_cut.py"),original={str(k):digest(OUT/str(k)/"receipt.json") for k in SEEDS},
               input_scale=magnitude,seeds=list(SEEDS),parameters=data_stamp,fit_only_calibration=True,
               physical_leads=len(table),clock_leads=clock,new_native_calls=0,independent_confirmation_opened=0)
    (RESULTS/"receipt.json").write_text(json.dumps(proof,indent=2)+"\n")
    print("Verified",len(table),"physical leads across three seeds and targeted motion controls",flush=True)


if __name__=="__main__":
    main()
