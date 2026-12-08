"""Compare member extension risks on the same held original trajectories."""

from fit_members import HERE, OLD_DOSE, STATE, STAGES

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from analyze_alignment import render
from fit_phase import GZIP, points, save, trusted
from kinematics_data import digest
from score_phase import pairs

BASE = ("native","simple_refit","strong_direct","prior_odd","prior_final","strict_history","ordinary_ridge",
        "ordinary_logit","frozen_point","fforma6","empirical","past_mean","persistence")
ARMS = (*STATE,"batch_blend")
DESIGNS = ("old_120","new_120","union_240","old_full","expanded_full")
METRICS = ("mse","mean_field","dynamic","first","early5","late5","lag1","lag4")
KEY = ["domain","phase","panel","role","file","member","origin","rate","stratum"]
DISPLAY = {"native":"Native DiPred","simple_refit":"SimpleRes","frozen_point":"Frozen ridge",
           "prior_odd":"Prior odd response","old_full_aligned":"Prior signed point",
           "expanded_full_aligned":"Expanded full signed","expanded_full_matched_motion":"Expanded full motion",
           "old_120_aligned":"Old 120 signed","new_120_aligned":"New 120 signed","union_240_aligned":"Union 240 signed"}


def read(seeds):
    primary,base,identities = [],[],{}
    for seed in seeds:
        q = HERE/f"fits_{seed}"
        prior = OLD_DOSE/f"dose_120_{seed}"
        for folder in (q,prior):
            trusted(folder,"physical_leads.csv.gz")
            table = pd.read_csv(folder/"physical_leads.csv.gz",low_memory=False)
            assert table.seed.eq(seed).all()
            if folder==prior:
                table = table[table.checkpoint.isin(STAGES)].assign(side="old_120")
            primary.append(table)
        trusted(q,"references.csv.gz")
        base.append(pd.read_csv(q/"references.csv.gz",low_memory=False))
        identities[seed] = dict(new=digest(q/"receipt.json"),old120=digest(prior/"receipt.json"))
    raw,refs = pd.concat(primary,ignore_index=True),pd.concat(base,ignore_index=True)
    for data in (raw,refs):
        groups = [*KEY,"arm","checkpoint","seed"]+(["side"] if "side" in data else [])
        z = data.groupby(groups,dropna=False).lead.agg(["size","min","max","nunique"])
        assert z.eq({"size":20,"min":1,"max":20,"nunique":20}).all().all()
    return raw,refs,identities


def windows(raw,refs):
    a = pd.concat([points(g).assign(side=tag) for tag,g in raw.groupby("side")],ignore_index=True)
    b = points(refs).assign(side="external")
    assert set(DESIGNS)==set(a.side)
    return a,b


def references(tag,arm):
    if tag in ("new_120","union_240"):
        yield "old_120",arm
    if tag=="union_240":
        yield "new_120",arm
    if tag=="expanded_full":
        yield "old_full",arm
    if tag!="old_full":
        yield "old_full","aligned"
    if arm=="aligned":
        yield tag,"matched_motion"
    if arm!="batch_blend":
        yield tag,"batch_blend"
    for name in BASE:
        yield "external",name


def stats(a,b,out,seeds):
    paired,absolute = [],[]
    rng = np.random.default_rng(25531)
    if len(seeds)>1:
        a = pd.concat((a.assign(seed=a.seed.astype(str)),a.assign(seed="mean_seed")),ignore_index=True)
        b = pd.concat((b.assign(seed=b.seed.astype(str)),b.assign(seed="mean_seed")),ignore_index=True)
    for (domain,panel,seed,step),data in a.groupby(["domain","panel","seed","checkpoint"]):
        current = b[b.domain.eq(domain)&b.panel.eq(panel)&b.seed.eq(seed)]
        for label,t,u in (("all",data,current),("stable",data[data.stratum.eq("stable")],current[current.stratum.eq("stable")]),
                          ("transition",data[data.stratum.eq("transition")],current[current.stratum.eq("transition")])):
            if t.empty:
                continue
            preds = {k:g.groupby("file")[list(METRICS)].mean() for k,g in t.groupby(["side","arm"])}
            preds.update({("external",k):g.groupby("file")[list(METRICS)].mean() for k,g in u.groupby("arm")})
            tag = dict(domain=domain,panel=panel,seed=seed,checkpoint=step,subset=label)
            for (side,arm),q in preds.items():
                absolute.append(dict(**tag,side=side,arm=arm,files=len(q),**q.mean().to_dict()))
                if side=="external":
                    continue
                for ref,rm in dict.fromkeys(references(side,arm)):
                    if (side,arm)==(ref,rm):
                        continue
                    prior = preds[ref,rm]
                    assert set(prior.index)==set(q.index)
                    for metric in METRICS:
                        p = pairs(q[[metric]],prior[[metric]],metric,rng)
                        if p:
                            paired.append(dict(**tag,side=side,arm=arm,ref_side=ref,ref_arm=rm,metric=metric,**p))
    pd.DataFrame(paired).to_csv(out/"paired.csv",index=False)
    pd.DataFrame(absolute).to_csv(out/"absolute.csv",index=False)


def interaction(a,b,out):
    base = b[b.arm.eq("frozen_point")].set_index([*KEY,"seed"]).mse
    drop = [*KEY,"seed","checkpoint"]
    q = a[a.side.isin(("old_full","expanded_full")) & a.arm.isin(STATE)].set_index(
        [*drop,"side","arm"]).mse.unstack(("side","arm"))
    level = q.index.droplevel("checkpoint")
    ref = base.loc[level].to_numpy().clip(min=1e-15)
    gain = {arm:100*(q["old_full",arm]-q["expanded_full",arm]).to_numpy()/ref for arm in STATE}
    q = q.index.to_frame(index=False).assign(**gain,interaction=gain["aligned"]-gain["matched_motion"])
    q.to_csv(out/"signed_context_interaction.csv.gz",index=False,compression=GZIP)
    rng = np.random.default_rng(73102)
    report = []
    vals = ["aligned","matched_motion","interaction"]
    for (domain,panel,stage),d in q.groupby(["domain","panel","checkpoint"]):
        files = d.groupby("file")[vals].mean()
        picks = rng.integers(0,len(files),size=(3500,len(files)))
        limits = np.quantile(files.to_numpy()[picks].mean(1),[.025,.975],axis=0)
        for i,m in enumerate(vals):
            report.append(dict(domain=domain,panel=panel,stage=stage,metric=m,effect_pp=files[m].mean(),
                               group_lo=limits[0,i],group_hi=limits[1,i],n=len(files)))
    pd.DataFrame(report).to_csv(out/"signed_context_summary.csv",index=False)


def figures(raw,refs,out):
    q = raw[raw.checkpoint.eq(STAGES[-1])].copy()
    q["arm"] = q.side+"_"+q.arm
    p = pd.concat((q[q.arm.isin(DISPLAY)],refs[refs.arm.isin(DISPLAY)]),ignore_index=True)
    keys = ["domain","panel","arm","lead"]
    selected = p.groupby([*keys,"file"]).mse.mean().groupby(level=keys).mean()
    for (domain,panel),r in selected.groupby(level=["domain","panel"]):
        wide = r.droplevel(["domain","panel"]).unstack("arm")
        assert wide.index.tolist()==list(range(1,21)) and set(wide)==set(DISPLAY)
        render(wide,DISPLAY,out/f"{domain}_{panel}_480")
    selected.rename("mse").reset_index().to_csv(out/"curves.csv",index=False)
    for f in out.glob("*.png"):
        with Image.open(f) as im:
            assert im.size==(1500,600),f


def run(seeds,out):
    out.mkdir(exist_ok=True)
    raw,prev,identity = read(seeds)
    a,b = windows(raw,prev)
    a.to_csv(out/"windows.csv.gz",index=False,compression=GZIP)
    stats(a,b,out,seeds)
    interaction(a,b,out)
    figures(raw,prev,out)
    save(out,code=digest(Path(__file__)),fit=identity,native_frozen=True,no_future_selection=True,
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",default=[42])
    p.add_argument("--output",type=Path,default=HERE/"scores")
    a = p.parse_args()
    run(a.seeds,a.output)
