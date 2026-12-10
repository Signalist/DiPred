"""Compare the consolidated fit with staged and reference forecasts by file."""

from pathlib import Path

import pandas as pd

from analyze_alignment import render
from kinematics_data import digest
from run_innovations import KEYS, read_json, write
from sampling_context.score_context import METRICS, boot, gain
from score_innovations import shared_clock
from train_target_support import HERE


def main():
    dest=HERE/"capacity_results"
    p=dest/"leads.csv.gz"
    original=read_json(dest/"receipt.json")
    assert digest(p)==original["raw"]
    a=pd.read_csv(p)
    previous=HERE/"results"
    path=previous/"physical_leads.csv.gz"
    prior=read_json(previous/"receipt.json")
    assert digest(path)==prior["products"][path.name]
    b=pd.read_csv(path)
    b=b[b.seed.isin(a.seed.unique())&b.arm.isin(("native","simple_refit","strong_native","free_convex","fit_blend"))]
    anchor=a.arm.eq("wide_native") & a.checkpoint.eq(0)
    a.loc[anchor,"arm"]="frozen_orthogonal"
    arm=a.arm.str.startswith("wide")&a.checkpoint.eq(600)
    a.loc[arm,"arm"]=a.loc[arm,"arm"]+"_600"
    t=pd.concat([a,b],ignore_index=True)
    grouped=t.groupby([*KEYS,"seed","arm"]).lead
    assert grouped.size().eq(20).all() and grouped.nunique().eq(20).all()
    t=t.assign(first=t.mse.where(t.lead.eq(1)),early5=t.mse.where(t.lead.le(5)),late5=t.mse.where(t.lead.ge(16)))
    results=[]
    for panel,r in t.groupby("panel"):
        for scope,z in (("whole",r),("common_clock",shared_clock(r))):
            for rate,v in [("all",z),*((str(k),q) for k,q in z.groupby("rate"))]:
                for seed,frame in [(0,v),*v.groupby("seed")]:
                    names=METRICS if scope=="whole" else ("mse",)
                    f=frame.groupby(["group","file","arm"])[list(names)].mean()
                    for metric in names:
                        w=f[metric].unstack("arm")
                        for a in ("wide_native","wide_proxy","wide_history","stacked"):
                            for b in ("stacked","incumbent","wide_native","wide_proxy","wide_history",
                                      "strict_history","native","simple_refit","strong_native","free_convex",
                                      a+"_600"):
                                if a==b or b not in w:
                                    continue
                                pair=w[[a,b]].dropna()
                                estimate=boot(pair,gain)
                                if estimate:
                                    results.append(dict(panel=panel,scope=scope,rate=rate,seed=seed,
                                                   metric=metric,arm=a,reference=b,**estimate))
    comp=pd.DataFrame(results)
    paired=dest/"paired.csv"
    comp.to_csv(paired,index=False)
    labels=dict(native="Native",simple_refit="SimpleRes",strong_native="Strong Native-aware",
                incumbent="Frozen incumbent",stacked="Two consecutively fitted heads",
                wide_native="Wide Native-aware",wide_proxy="Wide, history query",wide_history="Wide, X-only")
    by_file=t.groupby(["panel","rate","file","arm","lead"]).mse.mean()
    g=by_file.groupby(level=["panel","rate","arm","lead"]).mean().reset_index()
    curves=dest/"curves.csv"
    g.to_csv(curves,index=False)
    for (panel,rate),q in g.groupby(["panel","rate"]):
        render(q.pivot(index="lead",columns="arm",values="mse"),labels,dest/f"{panel}_rate{rate}")
    paths=(paired,curves,*sorted(dest.glob("*.png")))
    write(dest/"comparison.json",dict(code=digest(Path(__file__)),source=digest(dest/"receipt.json"),
          original_reference=digest(previous/"receipt.json"),products={r.name:digest(r) for r in paths},
          independent_confirmation_opened=0))
    picked=comp[comp.rate.eq("all")&comp.scope.eq("whole")&comp.seed.eq(0)&comp.metric.eq("mse")&
                comp.reference.isin(["stacked","wide_native","wide_history","wide_proxy","wide_native_600"])]
    print(picked[["panel","arm","reference","effect_pct","file_lo","file_hi"]].round(3).to_string(index=False),flush=True)


if __name__=="__main__":
    main()
