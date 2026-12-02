"""Pair each autonomous readout with its frozen parent and its capacity-matched ablations."""
from pathlib import Path

import pandas as pd

from .data import ROOT
from .residual_change import ARMS
from .residual_change_closed import ARMS as LEGAL
from .simple_res_dynamics_score import PERIODS

R=ROOT/"results"
TAG="residual_change"


def releases():
    out=[]
    for seed in (42,7):
        prefix="simple_res_correspondence_long"
        tables={a:pd.read_csv(R/f"{prefix}_{a}_{seed}_windows.csv.gz") for a in ("simple","pool_fixed")}
        for stage in ("common","closed"):
            for arm in LEGAL:
                modes=("normal","clear","unordered","mean_release") if stage=="closed" and arm=="evolve" else ("normal",)
                for action in modes:
                    name=stage+"_"+arm+"_"+action
                    tables[name]=pd.read_csv(R/f"{TAG}_{stage}_{arm}_w12_{seed}_{action}_windows.csv.gz")
        keys=["condition","file","origin","t"]
        for name,rows in tables.items():
            if name in ("simple","pool_fixed"):continue
            stage,arm,action=name.split("_",2)
            controls=["simple","pool_fixed"]
            if arm=="evolve" and action=="normal":
                controls.extend(stage+"_"+other+"_normal" for other in ("direct","flat","reset"))
                if stage=="closed":
                    controls.extend("closed_evolve_"+s for s in ("clear","unordered","mean_release"))
            for control in controls:
                x=rows.merge(tables[control][keys+["mse","dc"]],on=keys,suffixes=("","_ref"),validate="one_to_one")
                assert len(x)==len(rows)==480
                for lo,hi in PERIODS:
                    sub=x[(x.t>=lo-1)&(x.t<hi)]
                    per=sub.groupby(["condition","file"])[["mse","dc","mse_ref","dc_ref"]].mean()
                    by=per.groupby("condition").mean()
                    for re,m in [("equal_Re",by.mean()),*by.iterrows()]:
                        f=per if re=="equal_Re" else per.xs(re)
                        gain=m.mse_ref-m.mse
                        dc=m.dc_ref-m.dc
                        out.append(dict(seed=seed,head=name,control=control,lo=lo,hi=hi,condition=re,
                                  mse=m.mse,ref_mse=m.mse_ref,gain_pct=100*gain/m.mse_ref,
                                  mean_pp=100*dc/m.mse_ref,wave_pp=100*(gain-dc)/m.mse_ref,
                                  better=int((f.mse<f.mse_ref).sum()),files=len(f)))
    tab=pd.DataFrame(out)
    tab.to_csv(R/f"{TAG}_release_summary.csv",index=False)
    print(tab.query('head=="closed_evolve_normal" and lo==21 and hi==200 and condition=="equal_Re"')[
        ["seed","control","mse","gain_pct","mean_pp","wave_pp","better"]].to_string(index=False))


def common():
    tables=[]
    for width,arms in ((12,ARMS),(24,("evolve","reset","oracle_direct"))):
        for seed in (42,7):
            for arm in arms:
                for role in ("fit","dev"):
                    d=pd.read_csv(R/f"{TAG}_{arm}_w{width}_{seed}_{role}.csv.gz")
                    for lo,hi in ((1,20),(21,40),(21,200),(161,200)):
                        period=d[(d.t>=lo-1)&(d.t<hi)]
                        cols=["base","gain","wave_gain","delta_energy","delta_error","delta_dot","step_energy"]
                        f=period.groupby(["condition","file"])[cols].mean()
                        by=f.groupby("condition").mean()
                        for re,m in [("equal_Re",by.mean()),*by.iterrows()]:
                            q=f if re=="equal_Re" else f.xs(re)
                            tables.append(dict(arm=arm,width=width,seed=seed,role=role,condition=re,lo=lo,hi=hi,
                                gain_pct=100*m.gain/m.base,wave_pp=100*m.wave_gain/m.base,
                                delta_r2=100*(1-m.delta_error/m.delta_energy),
                                delta_cos=m.delta_dot/(m.step_energy*m.delta_energy)**.5,
                                better=int((q.gain>0).sum()),files=len(q)))
    pd.DataFrame(tables).to_csv(R/f"{TAG}_common_summary.csv",index=False)


if __name__=="__main__":
    common()
    releases()
