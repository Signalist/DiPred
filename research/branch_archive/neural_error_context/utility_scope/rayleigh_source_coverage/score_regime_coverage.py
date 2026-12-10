"""Score source coverage crossover effects at paired held original files."""

from coverage_design import HERE, PHYSICAL, regime

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from analyze_alignment import render
from context_data import MOTION, SIGNED
from fit_phase import GZIP, points, save, trusted
from fit_regime_coverage import STAGES
from kinematics_data import digest
from score_phase import pairs

METRICS = ("mse","dynamic","mean_field","first","early5","late5","lag1","lag4")
MODELS = (SIGNED,MOTION,"batch_blend")
KEY = ["domain","panel","role","file","member","origin","rate","stratum"]
DISPLAY = {"native":"Native DiPred","simple_refit":"SimpleRes","frozen_point":"Frozen ridge","prior_aligned":"Prior signed point",
           "near_aligned":"Covered signed","away_aligned":"Swapped signed",
           "near_matched_motion":"Covered motion","away_matched_motion":"Swapped motion"}


def summarize(w):
    table = pd.concat([points(p).assign(experiment=exp,side=side) for (exp,side),p in w.groupby(["experiment","side"])],
                      ignore_index=True)
    return regime(table)


def measured(a,b,metric,rng):
    return pairs(a[[metric]],b[[metric]],metric,rng)


def states(folders):
    truth,refs = [],[]
    for path in folders:
        trusted(path,"physical_leads.csv.gz")
        trusted(path,"references.csv.gz")
        truth.append(pd.read_csv(path/"physical_leads.csv.gz",low_memory=False))
        refs.append(pd.read_csv(path/"references.csv.gz",low_memory=False))
    a,b = (pd.concat(q,ignore_index=True) for q in (truth,refs))
    for f,key in ((a,["experiment","side"]),(b,[])):
        counts = f.groupby([*KEY,*key,"arm","seed","checkpoint"],dropna=False).lead.agg(["size","min","max","nunique"])
        assert counts.eq({"size":20,"min":1,"max":20,"nunique":20}).all().all()
    return a,b


def cover_window_scores(q,b):
    sources = []
    for tag,ra,rb,_ in PHYSICAL:
        select = q[q.experiment.eq(tag) & q.domain.eq("rayleigh_benard") & q.rayleigh.isin((ra,rb))]
        near = (select.rayleigh.eq(ra) & select.side.eq("A")) | (select.rayleigh.eq(rb) & select.side.eq("B"))
        sources.append(select.assign(group=np.where(near,"near","away")))
    a = q[q.experiment.eq("activity") & q.panel.eq("activity") & q.stratum.isin(("stable","transition"))]
    high = (a.stratum.eq("transition") & a.side.eq("high")) | (a.stratum.eq("stable") & a.side.eq("low"))
    sources.append(a.assign(group=np.where(high,"near","away")))
    rows = pd.concat(sources,ignore_index=True)
    keys = [*KEY,"seed","experiment","arm","checkpoint"]
    left = rows[rows.group.eq("near")][keys+list(METRICS)]
    right = rows[rows.group.eq("away")][keys+list(METRICS)]
    merged = left.merge(right,on=keys,validate="one_to_one",suffixes=("_near","_away"))
    prior = b[b.arm.eq("frozen_point")][[*KEY,"seed",*METRICS]].rename(columns={k:f"{k}_ridge" for k in METRICS})
    a = merged.merge(prior,on=[*KEY,"seed"],validate="many_to_one")
    assert len(a)*2==len(rows)
    return regime(a)


def to_file(a):
    idx = ["experiment","domain","panel","stratum","rayleigh","file","checkpoint","seed","arm"]
    vals = [f"{k}_{w}" for k in METRICS for w in ("near","away","ridge")]
    per = a.groupby(idx,dropna=False)[vals].mean().reset_index()
    for k in METRICS:
        per[f"{k}_effect_over_ridge_pct"] = 100*(per[f"{k}_away"]-per[f"{k}_near"])/per[f"{k}_ridge"]
    return per


def paired_summary(data,out,multi):
    rng = np.random.default_rng(7401)
    report = []
    s = data
    if multi:
        s = pd.concat((s.assign(seed=s.seed.astype(str)),s.assign(seed="mean_seed")),ignore_index=True)
    for scope,q in (("crossover",s),("thermal_pooled",s[s.experiment.ne("activity")].assign(experiment="thermal_pooled"))):
        labels = ["experiment","domain","panel","checkpoint","seed","arm"]
        views = {
            "all": (q,labels),
            "group": (q,labels+["rayleigh"]),
            "activity_split":(q[q.experiment.eq("activity")],labels+["stratum"]),
        }
        for name,(values,cols) in views.items():
            if scope=="thermal_pooled" and name!="all":
                continue
            for info,p in values.groupby(cols,dropna=False):
                data_per_file = p.groupby("file")[[f"{m}_{u}" for m in METRICS for u in ("near","away","ridge")]].mean()
                for metric in METRICS:
                    near,away = [data_per_file[[f"{metric}_{side}"]].rename(columns={f"{metric}_{side}":metric})
                                 for side in ("near","away")]
                    qv = measured(near,away,metric,rng)
                    if qv:
                        report.append(dict(zip(cols,info),scope=scope,subset=name,metric=metric,**qv))
    table = pd.DataFrame(report)
    table.to_csv(out/"crossover.csv",index=False)


def interaction(data,out,multi):
    rng = np.random.default_rng(83562)
    a = data
    if multi:
        a = pd.concat((a.assign(seed=a.seed.astype(str)),a.assign(seed="mean_seed")),ignore_index=True)
    result = []
    split = ["domain","panel","checkpoint","seed"]
    for info,q in a.groupby(split):
        for scope,u in (("physical_covers",q[q.experiment.ne("activity")]),
                        ("activity_covers",q[q.experiment.eq("activity")])):
            if u.empty:
                continue
            for m in METRICS:
                k = f"{m}_effect_over_ridge_pct"
                t = u.groupby(["file","arm"])[k].mean().unstack()
                assert t.notna().all().all()
                signed = (t[SIGNED]-t[MOTION]).to_numpy()
                draw = rng.integers(0,len(signed),size=(3000,len(signed)))
                lo,hi = np.quantile(signed[draw].mean(1),[.025,.975])
                result.append(dict(zip(split,info),scope=scope,metric=m,files=len(signed),
                                    signed_minus_motion_pp=signed.mean(),group_lo=lo,group_hi=hi))
    pd.DataFrame(result).to_csv(out/"signed_interaction.csv",index=False)


def absolute(q,b,out,multi):
    x = q
    y = b
    if multi:
        x = pd.concat((x.assign(seed=x.seed.astype(str)),x.assign(seed="mean_seed")),ignore_index=True)
        y = pd.concat((y.assign(seed=y.seed.astype(str)),y.assign(seed="mean_seed")),ignore_index=True)
    keys = ["domain","panel","checkpoint","arm","seed"]
    collected,report = [],[]
    rng = np.random.default_rng(98636)
    for (scope,side,ck),s in x.groupby(["experiment","side","checkpoint"]):
        t = pd.concat((s,y.assign(checkpoint=ck).reindex(columns=s.columns)),ignore_index=True)
        per = t.groupby([*keys,"file"])[list(METRICS)].mean().reset_index()
        agg = per.groupby(keys)[list(METRICS)].mean().reset_index().assign(experiment=scope,side=side)
        collected.append(agg)
        for (domain,panel,seed),p in per.groupby(["domain","panel","seed"]):
            a = {arm:f.set_index("file") for arm,f in p.groupby("arm")}
            for method in MODELS:
                for other in ("frozen_point","prior_aligned","prior_odd","native","simple_refit","strong_direct",
                              "strict_history","empirical","fforma6","batch_blend",MOTION):
                    if other==method:
                        continue
                    for metric in ("mse","dynamic","first","early5","late5"):
                        ans = pairs(a[method],a[other],metric,rng)
                        if ans:
                            report.append(dict(domain=domain,panel=panel,seed=seed,arm=method,reference=other,
                                               checkpoint=ck,experiment=scope,side=side,metric=metric,**ans))
    pd.concat(collected,ignore_index=True).to_csv(out/"absolute.csv",index=False)
    pd.DataFrame(report).to_csv(out/"absolute_pairs.csv",index=False)


def plot(raw,refs,out):
    stage = raw.checkpoint.max()
    first = regime(raw[raw.checkpoint.eq(stage) & raw.arm.isin(STATE_ARMS)].copy())
    match = []
    for tag,a,b,_ in PHYSICAL:
        d = first[first.experiment.eq(tag) & first.rayleigh.isin((a,b))]
        near = (d.rayleigh.eq(a) & d.side.eq("A")) | (d.rayleigh.eq(b) & d.side.eq("B"))
        match.append(d.assign(arm=pd.Series(np.where(near,"near_","away_"),index=d.index).str.cat(d.arm)))
    r = regime(refs[refs.arm.isin(DISPLAY)].copy())
    data = pd.concat(match,ignore_index=True)
    files = set(data.file)
    sources = pd.concat((data,r[r.file.isin(files) & r.domain.eq("rayleigh_benard")]),ignore_index=True)
    level = ["panel","lead","arm"]
    mean = sources.groupby([*level,"file"]).mse.mean().groupby(level=level).mean()
    for panel,g in mean.groupby(level="panel"):
        frame = g.droplevel("panel").unstack("arm")
        assert frame.index.tolist()==list(range(1,21)) and set(DISPLAY)<=set(frame.columns)
        render(frame,DISPLAY,out/f"thermal_{panel}_{stage}")
    mean.rename("mse").reset_index().to_csv(out/"curves.csv",index=False)
    for f in out.glob("*.png"):
        with Image.open(f) as im:
            assert im.size==(1500,600),f


def run(paths,out):
    out.mkdir(exist_ok=True)
    raw,baseline = states(paths)
    q,b = summarize(raw),points(baseline)
    raw_covered = cover_window_scores(q,b)
    covered = to_file(raw_covered)
    covered.to_csv(out/"file_crossover.csv.gz",index=False,compression=GZIP)
    raw_covered.to_csv(out/"window_crossover.csv.gz",index=False,compression=GZIP)
    paired_summary(covered,out,len(paths)>1)
    interaction(covered,out,len(paths)>1)
    absolute(q,b,out,len(paths)>1)
    plot(raw,baseline,out)
    save(out,fit={p.name:digest(p/"receipt.json") for p in paths},
         code=digest(Path(__file__)),original_file_dependency=True,new_native_denoises=0,new_confirmation_opened=0)


STATE_ARMS = (SIGNED,MOTION)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fits",nargs="*",type=Path,default=[HERE/"fits_42"])
    p.add_argument("--output",type=Path,default=HERE/"scores")
    a = p.parse_args()
    run(a.fits,a.output)
