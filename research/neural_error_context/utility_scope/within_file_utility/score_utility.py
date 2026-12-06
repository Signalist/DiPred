"""Score complete physical forecasts, matched references and true utility reversal pairs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired, render
from fit_utility import HERE, KEYS, SCREEN, restore
from history_basis import native_defaults
from kinematics_data import device, digest
from local_data import load_pool
from physical_metrics import rows as physical_rows
from rank_utility import compare
from readout_data import FIT, VALID
from score_calibrator import METRICS
from score_directions import IDS
from utility_model import ANCHORS, ARMS


PREVIOUS = HERE.parent/"revision_risk/screen/canonical/physical_leads.csv.gz"
GROUP = ["anchor","role","domain","file","rate","seed","arm"]
DISPLAY = dict(native="Native DiPred",fixed="Frozen anchor",point="Ordinary point MSE",
               current_utility="Current utility",within_file="Within-file utility",cross_file="Cross-file utility",
               motion_within_file="Within-file observed motion")


@torch.inference_mode()
def evaluate(pool, table, models, seed):
    future, scores = [], {k:[] for k in models}
    for first in range(0,len(table),12):
        group = slice(first,first+12)
        x,h,c,q,e,y = (pool[k][group] for k in KEYS)
        rows = [dict(r,seed=seed) for r in table.iloc[group].to_dict("records")]
        bases = dict(zip(ANCHORS,(h,c)))
        for a,v in bases.items():
            info = [dict(row,anchor=a) for row in rows]
            future.extend(physical_rows(info,"fixed",v,y,v))
        for arm,model in models.items():
            with torch.autocast("cuda",dtype=torch.bfloat16):
                result,utility,_ = model(x,h,c,q,e)
            for a,centre in bases.items():
                info = [dict(row,anchor=a) for row in rows]
                future.extend(physical_rows(info,arm,result[a],y,centre))
            scores[arm].append(utility["strong_history"].mean((2,3,4)))
    return pd.DataFrame(future),{k:torch.cat(v) for k,v in scores.items()}


def references(data,seed):
    key = [*IDS,"anchor","lead"]
    old = pd.read_csv(PREVIOUS,low_memory=False)
    ref = old[~old.arm.isin(("point","within_file","fixed","same_issue","donor_revision"))]
    ref = ref.assign(arm=ref.arm.replace({"aligned_revision":"staggered_revision"}),seed=seed)
    actual = data[data.arm.eq("fixed")]
    joint = actual.merge(old[old.arm.eq("fixed")][key+["mse"]],on=key,validate="one_to_one")
    assert len(joint)==len(actual)
    assert ((joint.mse_x-joint.mse_y).abs()<=1e-9+1e-7*joint.mse_y).all()
    return pd.concat((data,ref),ignore_index=True)


def report(data,out):
    key = [*IDS,"anchor","seed","arm","lead"]
    assert not data.duplicated(key).any()
    assert data.groupby(key[:-1]).lead.nunique().eq(20).all()
    data.to_csv(out/"physical_leads.csv.gz",index=False)
    risk = data.groupby(GROUP)[["mse","dynamic","lag1","lag4","mean_field","energy","dot","fluctuation","fluct_corr"]].mean()
    for name,mask in (("first",data.lead.eq(1)),("early5",data.lead.le(5)),("late5",data.lead.ge(16))):
        risk[name] = data[mask].groupby(GROUP).mse.mean()
    f = risk.reset_index()
    f.to_csv(out/"files.csv.gz",index=False)
    f.groupby(["anchor","domain","file","arm"])[[*METRICS,"energy","dot"]].mean().groupby(
        level=["anchor","domain","arm"]).mean().to_csv(out/"absolute.csv")
    raw = data.groupby([*GROUP,"lead"]).mse.mean()
    curves = raw.groupby(level=["anchor","domain","rate","arm","lead"]).mean().reset_index()
    curves.to_csv(out/"curves.csv",index=False)
    for (anchor,domain,rate),g in curves.groupby(["anchor","domain","rate"]):
        if domain in ("source","numerical_cylinder","rayleigh_benard"):
            y = g[g.arm.isin(DISPLAY)].pivot(index="lead",columns="arm",values="mse")
            render(y,DISPLAY,out/f"{anchor}_{domain}_r{rate}")
    results = []
    for anchor,s in f.groupby("anchor"):
        for scope,block in [("all",s),*s.groupby("domain")]:
            for a in ARMS:
                for b in sorted(set(block.arm)-{a}):
                    metrics = METRICS if a=="within_file" else ("mse","dynamic","lag4")
                    for metric in metrics:
                        stat = paired(block[block.arm.isin((a,b))],metric,"arm",a,b)
                        if stat:
                            results.append(dict(anchor=anchor,domain=scope,arm=a,reference=b,metric=metric,**stat))
    pd.DataFrame(results).to_csv(out/"paired.csv",index=False)


def main(a):
    device()
    native_defaults()
    models = {k:restore(a.output,a.seed,k) for k in ARMS}
    pool,index,dev = load_pool(VALID)
    raw,scores = evaluate(pool,index,{k:v[0] for k,v in models.items()},a.seed)
    assert len(raw)==89280 and index.groupby(["domain","file"]).ngroups==63
    out = a.output/"scores"
    out.mkdir(exist_ok=True)
    report(references(raw,a.seed),out)
    train,train_rows,_ = load_pool(FIT)
    assert set(zip(index.domain,index.file)).isdisjoint(zip(train_rows.domain,train_rows.file))
    compare(train,train_rows,pool,index,scores,models["point"][0].scale,out)
    (out/"receipt.json").write_text(json.dumps(dict(
        seed=a.seed,code=digest(Path(__file__)),rank_code=digest(HERE/"rank_utility.py"),weights={k:v[1]["weights"] for k,v in models.items()},
        development=dev,development_original_files=63,development_windows=372,model_physical_rows=len(raw),
        reference_score=digest(PREVIOUS),new_denoises=0,independent_confirmation_opened=0,
    ),indent=2)+"\n")
    print("Scored 372 physical issues and file-paired reversals.",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--output",type=Path,default=SCREEN)
    main(p.parse_args())
