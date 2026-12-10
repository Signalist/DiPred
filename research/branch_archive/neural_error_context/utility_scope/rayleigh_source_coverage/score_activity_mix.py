"""Compare matched distinct-window counts and complementary activity risk."""

from coverage_design import HERE

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from analyze_alignment import render
from context_data import MOTION, SIGNED
from fit_phase import GZIP, points, save, trusted
from kinematics_data import digest
from score_phase import pairs
from score_regime_coverage import KEY, METRICS, MODELS

FINAL = 480
DISPLAY = {"native":"Native DiPred","simple_refit":"SimpleRes","prior_aligned":"Prior signed point",
           "high":"High-change only","low":"Low-change only","mixed_40":"Mixed, 40 windows",
           "mixed_80":"Mixed, 80 windows"}


def read(seeds):
    all_models,external,receipts = [],[],{}
    for seed in seeds:
        for folder in (HERE/f"fits_{seed}",HERE/f"mixed_activity_{seed}"):
            trusted(folder,"physical_leads.csv.gz")
            a = pd.read_csv(folder/"physical_leads.csv.gz",low_memory=False)
            a = a[a.experiment.isin(("activity","activity_mix"))]
            s = a.groupby([*KEY,"side","arm","seed","checkpoint"]).lead.agg(["size","min","max","nunique"])
            assert s.eq({"size":20,"min":1,"max":20,"nunique":20}).all().all()
            all_models.append(a)
            receipts[folder.name] = digest(folder/"receipt.json")
        ref = HERE/f"fits_{seed}"
        trusted(ref,"references.csv.gz")
        external.append(pd.read_csv(ref/"references.csv.gz",low_memory=False))
    return pd.concat(all_models,ignore_index=True),pd.concat(external,ignore_index=True),receipts


def build(raw,base):
    out = [points(g).assign(side=side) for side,g in raw.groupby("side")]
    original = pd.concat(out,ignore_index=True)
    keys = [*KEY,"checkpoint","seed","arm"]
    mixed = original[original.side.isin(("mixed_a","mixed_b"))]
    assert mixed.groupby(keys).side.nunique().eq(2).all()
    risk = mixed.groupby(keys)[list(METRICS)].mean().reset_index().assign(side="mixed_40")
    a = pd.concat((original,risk),ignore_index=True)
    b = points(base).assign(side="reference")
    return a,b


def compare(a,b,out,seeds):
    ret,absdata = [],[]
    rng = np.random.default_rng(64091)
    if len(seeds)>1:
        a = pd.concat((a.assign(seed=a.seed.astype(str)),a.assign(seed="mean_seed")),ignore_index=True)
        b = pd.concat((b.assign(seed=b.seed.astype(str)),b.assign(seed="mean_seed")),ignore_index=True)
    for step,data in a.groupby("checkpoint"):
        for scope,rows in (("all",data),("stable",data[data.stratum.eq("stable")]),
                           ("transition",data[data.stratum.eq("transition")])):
            for (domain,panel,sd),d in rows.groupby(["domain","panel","seed"]):
                candidates = {key:q.groupby("file")[list(METRICS)].mean() for key,q in d.groupby(["side","arm"])}
                reference = b[b.domain.eq(domain)&b.panel.eq(panel)&b.seed.eq(sd)]
                if scope!="all":
                    reference = reference[reference.stratum.eq(scope)]
                candidates.update({("reference",n):p.groupby("file")[list(METRICS)].mean()
                                   for n,p in reference.groupby("arm")})
                meta = dict(domain=domain,panel=panel,seed=sd,checkpoint=step,scope=scope)
                for (side,arm),f in candidates.items():
                    absdata.append(dict(**meta,side=side,arm=arm,**f.mean().to_dict()))
                    if side=="reference":
                        continue
                    targets = [("reference",r) for r in ("prior_aligned","prior_odd","frozen_point","simple_refit",
                                                           "strong_direct","native","empirical","strict_history")]
                    if side.startswith("mixed_"):
                        targets.extend((item,arm) for item in ("mixed_40","mixed_80","high","low"))
                    if arm==SIGNED:
                        targets.extend(((side,MOTION),(side,"batch_blend")))
                    for r in targets:
                        if r==(side,arm):
                            continue
                        for m in METRICS:
                            ans = pairs(f[[m]],candidates[r][[m]],m,rng)
                            if ans:
                                ret.append(dict(**meta,side=side,arm=arm,ref_side=r[0],ref_arm=r[1],metric=m,**ans))
    pd.DataFrame(ret).to_csv(out/"paired.csv",index=False)
    pd.DataFrame(absdata).to_csv(out/"absolute.csv",index=False)


def plot(raw,ref,out):
    a = raw[(raw.arm.eq(SIGNED)) & raw.checkpoint.eq(FINAL) & raw.domain.eq("rayleigh_benard")].copy()
    a["arm"] = a.side.replace({"mixed_a":"mixed_40","mixed_b":"mixed_40"})
    b = ref[ref.arm.isin(DISPLAY) & ref.domain.eq("rayleigh_benard")]
    data = pd.concat((a,b),ignore_index=True)
    curves = []
    for scope,p in (("canonical",data[data.panel.eq("canonical")]),
                    ("stable",data[data.panel.eq("activity") & data.stratum.eq("stable")]),
                    ("transition",data[data.panel.eq("activity") & data.stratum.eq("transition")])):
        keys = ["arm","lead"]
        q = p.groupby([*keys,"file"]).mse.mean().groupby(level=keys).mean().unstack("arm")
        assert q.index.tolist()==list(range(1,21)) and set(DISPLAY)<=set(q)
        render(q,DISPLAY,out/f"thermal_{scope}")
        curves.append(q.reset_index().assign(scope=scope))
    pd.concat(curves,ignore_index=True).to_csv(out/"curves.csv",index=False)
    for f in out.glob("*.png"):
        with Image.open(f) as im:
            assert im.size==(1500,600),f


def run(seeds,out):
    out.mkdir(exist_ok=True)
    raw,ref,r = read(seeds)
    a,b = build(raw,ref)
    a.to_csv(out/"windows.csv.gz",index=False,compression=GZIP)
    compare(a,b,out,seeds)
    plot(raw,ref,out)
    save(out,fits=r,code=digest(Path(__file__)),seeds=list(seeds),risk_average_not_forecast_ensemble=True,
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",default=[42])
    p.add_argument("--output",type=Path,default=HERE/"mixed_scores")
    a = p.parse_args()
    run(a.seeds,a.output)
