"""Match extra released point competitors to the scored physical windows."""

import json

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired
from direction_data import by_ref, get_scope, prepare, subsets
from fit_material import set_device
from issue_panel import load_panel
from kinematics_data import digest
from material import ANCHOR, HERE
from physical_metrics import rows
from readout_data import VALID
from score_directions import IDS

EXTRAS=("linear","strong_direct","ordinary_ridge")
MEASURES=("mse","dynamic","lag1","lag4","mean_field")


@torch.inference_mode()
def refs():
    out=[]
    provenance={}
    for role in VALID:
        p=prepare(role)
        take=subsets(p,role)
        record,key=get_scope(role)
        provenance[role]=dict(sha=record["sha"],report=digest(key))
        meta=[dict(p["meta"][i],panel="canonical",stratum="canonical") for i in take]
        for begin in range(0,len(take),20):
            ix=take[begin:begin+20]
            y=p["y"][ix]
            library=by_ref(p["refs"][ix])
            for name in EXTRAS:
                out.extend(rows(meta[begin:begin+len(ix)],name,library[name],y,library[ANCHOR]))
    table,pool,activity=load_panel()
    scene=np.flatnonzero(table.phase.eq("development"))
    labels=[dict(v,panel="activity") for v in table.iloc[scene].to_dict("records")]
    provenance["observed_activity"]=activity["cache_sha"]
    for label in EXTRAS:
        y=pool["y"][scene]
        out.extend(rows(labels,label,pool[label][scene],y,pool[ANCHOR][scene]))
    return pd.DataFrame(out),provenance


def historical_wide(base):
    path=HERE.parents[1]/"unified_source_selection_wide.csv.gz"
    w=pd.read_csv(path)
    keep=base[base.role.eq("source_selection") & base.panel.eq("canonical") & base.arm.eq(ANCHOR)]
    key=["domain","file","origin","rate","lead"]
    assert not keep.duplicated(key).any() and not w.duplicated(key).any()
    joint=keep.merge(w,on=key,validate="one_to_one",suffixes=("_current",""))
    assert len(joint)==len(keep)==len(w)
    assert np.allclose(joint.target_fluctuation,joint.target_fluctuation_current,rtol=2e-6,atol=1e-10)
    count=joint.groupby(["file","origin"]).lead.nunique()
    assert count.eq(20).all()
    return joint.assign(role="source_selection",member=0),dict(
        path=path.name,score_hash=digest(path),windows=len(count),
        reused_released_point_with_32_residual_members=True,target_fluctuation_max_abs=float(
            (joint.target_fluctuation-joint.target_fluctuation_current).abs().max()))


def rows_for(seed_dir):
    d=pd.read_csv(seed_dir/"physical_leads.csv.gz",usecols=[
        *IDS,"panel","stratum","checkpoint","arm","lead","mse","dynamic","lag1","lag4","mean_field","target_fluctuation"])
    return d[d.checkpoint.eq(d.checkpoint.max())]


def report_point(case,refs,wide,out):
    keys=["panel","domain","stratum","role","rate","file","arm"]
    rows=case[case.arm.eq("native_material")]
    check=rows.groupby(["panel",*IDS]).lead.nunique()
    assert len(check)==414 and check.eq(20).all()
    matches=refs.groupby(["panel",*IDS]).lead.nunique()
    assert matches.index.equals(check.index) and matches.eq(20).all()
    records=[]
    for use in (False,True):
        if use:
            current=rows[rows.role.eq("source_selection") & rows.panel.eq("canonical")]
            raw=wide
        else:
            current=rows
            raw=refs
        a=current.groupby(keys)[list(MEASURES)].mean().reset_index()
        b=raw.groupby(keys)[list(MEASURES)].mean().reset_index()
        tables=pd.concat((a,b),ignore_index=True)
        for vals,k in tables.groupby(keys[:3]):
            for name in sorted(set(k.arm)-{"native_material"}):
                for metric in MEASURES:
                    g=k[k.arm.isin(("native_material",name))]
                    m=paired(g,metric,"arm","native_material",name)
                    if m:
                        records.append(dict(zip(keys[:3],vals),reference=name,metric=metric,**m))
    pd.DataFrame(records).to_csv(out,index=False)


def main():
    set_device()
    path=HERE/"supplement"
    path.mkdir(exist_ok=True)
    extra,lineage=refs()
    first=rows_for(HERE/"screen"/"42")
    wide,identity=historical_wide(first)
    extra.to_csv(path/"published_baselines.csv.gz",index=False)
    wide[["panel","stratum",*IDS,"arm","lead",*MEASURES]].to_csv(path/"wide_source.csv.gz",index=False)
    report_point(first,extra,wide,path/"screen_pairs.csv")
    all_paths=[HERE/"replication"/str(s) for s in (42,7,109)]
    if all((p/"receipt.json").is_file() for p in all_paths):
        frame=pd.concat([rows_for(p) for p in all_paths],ignore_index=True)
        group=["panel","stratum",*IDS,"arm","lead"]
        selected=frame.groupby(group)[[*MEASURES,"target_fluctuation"]].mean().reset_index()
        report_point(selected,extra,wide,path/"replication_pairs.csv")
    (path/"receipt.json").write_text(json.dumps(dict(code=digest(HERE/"references.py"),extra_sources=lineage,
        historical_wide=identity,extra_native_calls=0,scope_only_where_exact_window_keys_exist=True),
        indent=2)+"\n")
    print("Matched cached linear, strong direct, learned ridge and legal measured subset wide point.",flush=True)


if __name__=="__main__":
    main()
