"""Paired complete forecast scores for lag supervision and band controls."""

import argparse
from pathlib import Path

import pandas as pd
import torch

from analyze_alignment import render
from kinematics_data import digest
from motion_controls import SEEDS
from objective_joint_lead import restore as restore_reference
from physical_metrics import rows
from run_innovations import KEYS, read_json, write
from score_joint_lead import paired
from score_prefix import tensor_hash
from train_joint_lead import HERE as PREVIOUS, JointPanel
from train_lead_transition import Issued
from train_prefix import COMPRESS, configure
import train_residual_motion as lag_study
import train_spatial_band_motion as band_study

REFERENCES=("wide","native","simple_refit","strong_native","old_free","old_edge","fit_blend","free_boundary",
            "joint_boundary","wide_history","free_convex")
PREVIOUS_SOURCE=PREVIOUS/"results"
PLOTS=dict(native="Native",simple_refit="SimpleRes",wide="Frozen wide",free_boundary="First-lead trained",
           fit_blend="Frozen fitted mixture",vector="Signed lag targets",magnitude="Magnitude lag targets",
           low_only="Low band",full="All bands",full_proxy="History detail",full_shift="Displaced Native detail")


@torch.no_grad()
def issue(seed,split,study):
    bands=study is band_study
    panel=(band_study.BandPanel if bands else JointPanel)(split,seed)
    panel.prepare(Issued(seed))
    models=study.restore(seed)
    points={k:panel.issue(v,k if bands else "free") for k,v in models.items()}
    if bands:
        direct=restore_reference(seed,("free",))["free"]
        baseline=JointPanel.predict
        out=[]
        for i in range(0,len(panel.x),8):
            out.append(baseline(panel,direct,"free",slice(i,i+8))[0])
        points["free_boundary"]=torch.cat(out)
    forecast={k:tensor_hash(k,v) for k,v in points.items()}
    panel.target()
    report=pd.DataFrame([dict(r,seed=seed) for arm,value in points.items()
                         for r in rows(panel.meta,arm,value,panel.truth,panel.base)])
    scale=[band_study.band_rows(panel.idx,v,panel.truth,k).assign(seed=seed) for k,v in points.items()] if bands else []
    return report,scale,forecast


def references():
    path=PREVIOUS_SOURCE/"physical_leads.csv.gz"
    r=read_json(PREVIOUS_SOURCE/"receipt.json")
    assert digest(path)==r["products"][path.name]
    t=pd.read_csv(path)
    return t[t.arm.isin(REFERENCES)].copy()


def main(study,seeds,replay):
    configure()
    dest=lag_study.HERE/(("band_results" if replay else "band_screen") if study is band_study else
                         ("lag_results" if replay else "lag_screen"))
    dest.mkdir(exist_ok=True)
    original=references()
    obs=[]
    power=[]
    predictions={}
    for seed in seeds:
        for panel in ("source_held","registered_replay") if replay else ("source_held",):
            r,z,q=issue(seed,panel,study)
            predictions[f"{seed}/{panel}"]=q
            s=original[original.seed.eq(seed)&original.panel.eq(panel)]
            if r.arm.eq("free_boundary").any():
                names=[*KEYS,"seed","lead"]
                a=r[r.arm.eq("free_boundary")].set_index(names).mse.sort_index()
                b=s[s.arm.eq("free_boundary")].set_index(names).mse.reindex(a.index)
                assert b.notna().all() and (a-b).abs().max()<1e-7
                r=r[~r.arm.eq("free_boundary")]
            obs.append(pd.concat((s,r),ignore_index=True))
            power.extend(z)
    data=pd.concat(obs,ignore_index=True)
    counts=data.groupby([*KEYS,"seed","arm"]).lead
    assert counts.size().eq(20).all() and counts.nunique().eq(20).all()
    data.to_csv(dest/"physical_leads.csv.gz",index=False,compression=COMPRESS)
    p=data.assign(first=data.mse.where(data.lead.eq(1)),early5=data.mse.where(data.lead.le(5)),
                  late5=data.mse.where(data.lead.ge(16)))
    v=paired(p,(*study.ARMS,"free_boundary"))
    v.to_csv(dest/"paired.csv",index=False)
    if power:
        z=pd.concat(power,ignore_index=True)
        z.to_csv(dest/"bands.csv.gz",index=False,compression=COMPRESS)
        columns=["panel","lag","arm"]
        means=z.groupby([*columns,"file"])[["low","horizontal","vertical","diagonal"]].mean()
        means=means.groupby(level=columns).mean().reset_index()
        means["detail"]=means[["horizontal","vertical","diagonal"]].sum(1)
        means["whole"]=means.low+means.detail
        means.to_csv(dest/"band_summary.csv",index=False)
    c=data.groupby(["panel","rate","file","arm","lead"]).mse.mean()
    c=c.groupby(level=["panel","rate","arm","lead"]).mean().reset_index()
    c.to_csv(dest/"curves.csv",index=False)
    for (panel,r),v2 in c.groupby(["panel","rate"]):
        labels={k:v for k,v in PLOTS.items() if k in v2.arm.unique()}
        render(v2.pivot(index="lead",columns="arm",values="mse"),labels,dest/f"{panel}_rate{r}")
    write(dest/"receipt.json",dict(code=digest(Path(__file__)),previous=digest(PREVIOUS_SOURCE/"receipt.json"),
          checkpoints={str(i):digest(study.OUT/str(i)/"freeze.json") for i in seeds},physical_leads=len(data),
          observed_only_sha256=predictions,products={f.name:digest(f) for f in dest.iterdir() if f.name!="receipt.json"},
          new_native_denoises=0,independent_confirmation_opened=0))
    s=v[v.seed.eq(0)&v.rate.eq("all")&v.scope.eq("whole")&v.arm.isin(study.ARMS)&
        v.metric.isin(("mse","first","lag1","lag4"))&v.reference.isin(("free_boundary","fit_blend","low_only"))]
    print(s[["panel","metric","arm","reference","effect_pct","file_lo","file_hi"]].round(3).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study",choices=("lag","band"),default="lag")
    p.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=[42])
    p.add_argument("--replay",action="store_true")
    a=p.parse_args()
    main(lag_study if a.study=="lag" else band_study,a.seeds,a.replay)
