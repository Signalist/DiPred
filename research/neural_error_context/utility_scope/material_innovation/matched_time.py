"""Verify shared physical targets and aggregate independently by rate and Reynolds group."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired
from episode_data import Support
from error_transition_clock import load_align
from fit_material import set_device
from kinematics_data import digest
from material import HERE

SEEDS=(42,7,109)
KEYS=["role","domain","file","member","origin","rate","boundary"]
REFS=("native_parallel","native_fixed","history_material","history_standalone","prior_final","simple_refit",
      "strong_state_history","ordinary_logit","empirical","wrong_time","motion_context")


def aggregate(seeds,keys,name):
    """Score seed-averaged forecasts by averaging losses of separately issued models."""
    out=[]
    for details,table in seeds.groupby(keys):
        if not isinstance(details,tuple):
            details=(details,)
        base=dict(zip(keys,details))
        for ref in REFS:
            comp=table[table.arm.isin(("native_material",ref))]
            if comp["arm"].nunique()!=2:
                continue
            match=paired(comp,"mse","arm","native_material",ref)
            risk=comp.groupby(["role","domain","file","rate","arm"]).mse.mean().unstack("arm").dropna()
            per=risk.groupby(level=["role","domain","file"]).mean()
            frac=100*(1-per.native_material/per[ref])
            if match:
                out.append(dict(base,reference=ref,**match,median_file_gain=float(frac.median()),
                                positive_files=int(frac.gt(0).sum()),mean_physical_mse=float(per.native_material.mean()),
                                reference_physical_mse=float(per[ref].mean()),scope=name))
    return out


def main(root):
    set_device()
    a,b,truth,provenance=load_align()
    assert len(a)==len(b)==len(truth)
    assert len(a)>0
    keys=pd.concat((a[KEYS],b[KEYS]),ignore_index=True).drop_duplicates()
    matches=[]
    for path,seed in [(HERE/"screen"/"42",42),*((root/str(seed),seed) for seed in SEEDS)]:
        src=path/"physical_leads.csv.gz"
        data=pd.read_csv(src,usecols=[*KEYS,"group","panel","stratum","checkpoint","lead","arm","mse"])
        d=data[data.checkpoint.eq(int(data.checkpoint.max())) & data.panel.eq("canonical")].merge(
            keys,on=KEYS,how="inner",validate="many_to_one")
        d["seed"]=seed
        d["experiment"]="screen" if path.parent.name=="screen" else "replication"
        assert len(d)==len(keys)*20*d.arm.nunique()
        for window in ("all_20","common_time"):
            select = d if window=="all_20" else d[(d.rate.eq(1)&d.lead.mod(2).eq(0))|
                                                   (d.rate.eq(2)&d.lead.le(10))].copy()
            lead = select.lead if window=="all_20" else np.where(select.rate.eq(1),select.lead//2,select.lead)
            matches.append(select.assign(window=window,reported_lead=lead))
    joined=pd.concat(matches,ignore_index=True)
    joined.to_csv(root/"rates_physical_leads.csv.gz",index=False)
    average=joined.groupby(["experiment","domain","group","file","role","rate","window","arm"]).mse.mean().reset_index()
    average.to_csv(root/"rates_files.csv",index=False)
    base=["experiment","domain","window"]
    result=aggregate(average,[*base,"rate"],"per_rate")
    result+=aggregate(average,[*base,"group"],"per_reynolds_group")
    controlled=average[average.domain.eq("numerical_controlled_cylinder")]
    unique=controlled.group.unique()
    assert set(unique)=={1781.0,8062.0,9000.0}
    for group in sorted(unique):
        removal=controlled[controlled.group.ne(group)].assign(excluded_group=group)
        result+=aggregate(removal,[*base,"excluded_group"],"leave_one_group_out")
    pd.DataFrame(result).to_csv(root/"rates_pairs.csv",index=False)
    stamp=dict(code=digest(Path(__file__)),preparation_code=digest(HERE/"error_transition_clock.py"),
               matched_exact_targets=len(a)*10,canonical_archive=provenance,leads_per_rate=10,
               residual_labels_used_only_for_clock_validation=True,development_only=True,new_native_calls=0)
    (root/"rates_receipt.json").write_text(json.dumps(stamp,indent=2)+"\n")
    print("Verified",len(a),"trajectory-window pairs on their same physical ten leads.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=HERE/"replication")
    main(p.parse_args().root)
