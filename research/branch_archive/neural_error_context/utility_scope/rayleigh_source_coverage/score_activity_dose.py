"""Check whether the 120-window dose restores the strongest absolute forecast."""

from coverage_design import HERE

import numpy as np
import pandas as pd
from PIL import Image

from analyze_alignment import render
from fit_phase import GZIP, points, save, trusted
from kinematics_data import digest
from score_activity_mix import DISPLAY, build, read
from score_phase import pairs

OUT = HERE/"dose_scores"
SEEDS = (42,7,109)
METRICS = ("mse","dynamic","mean_field","early5","late5","lag1","lag4")


def run():
    OUT.mkdir(exist_ok=True)
    raw,b,receipts = read(SEEDS)
    extra = []
    for seed in SEEDS:
        r = HERE/f"dose_120_{seed}"
        trusted(r,"physical_leads.csv.gz")
        a = pd.read_csv(r/"physical_leads.csv.gz",low_memory=False)
        assert a.side.eq("full_120").all() and a.seed.eq(seed).all()
        extra.append(a)
        receipts[r.name] = digest(r/"receipt.json")
    everything = pd.concat([raw,*extra],ignore_index=True)
    q,ref = build(everything,b)
    seen,ab = [],[]
    rng = np.random.default_rng(95027)
    for stage in (120,240,480):
        eligible = q[q.checkpoint.eq(stage)]
        for domain,d in eligible.groupby("domain"):
            for panel,g in d.groupby("panel"):
                for mode,area in (("all",g),("stable",g[g.stratum.eq("stable")]),
                                   ("transition",g[g.stratum.eq("transition")])):
                    if area.empty:
                        continue
                    r = ref[ref.domain.eq(domain)&ref.panel.eq(panel)]
                    if mode!="all":
                        r = r[r.stratum.eq(mode)]
                    cases = {node:h.groupby("file")[list(METRICS)].mean() for node,h in area.groupby(["side","arm"])}
                    cases.update({("reference",arm):sub.groupby("file")[list(METRICS)].mean() for arm,sub in r.groupby("arm")})
                    meta = dict(domain=domain,panel=panel,scope=mode,checkpoint=stage)
                    for (side,arm),a in cases.items():
                        ab.append(dict(side=side,arm=arm,**meta,**a.mean().to_dict()))
                        if side!="full_120":
                            continue
                        neighbors = [(n,arm) for n in ("mixed_40","mixed_80","high","low")]
                        neighbors += [("reference",n) for n in ("prior_aligned","prior_odd","frozen_point","native",
                                                                "simple_refit","strong_direct")]
                        for ref_side,ref_arm in neighbors:
                            for metric in METRICS:
                                t = pairs(a[[metric]],cases[ref_side,ref_arm][[metric]],metric,rng)
                                if t:
                                    seen.append(dict(arm=arm,side=side,ref_arm=ref_arm,ref_side=ref_side,
                                                     metric=metric,**meta,**t))
    pd.DataFrame(seen).to_csv(OUT/"paired.csv",index=False)
    pd.DataFrame(ab).to_csv(OUT/"absolute.csv",index=False)
    curves = []
    display = dict(DISPLAY,full_120="All 120 canonical")
    data = everything[everything.checkpoint.eq(480)&everything.arm.eq("aligned")].copy()
    data["arm"] = data.side.replace({"mixed_a":"mixed_40","mixed_b":"mixed_40"})
    old = b[b.arm.isin(display)]
    frame = pd.concat((data,old),ignore_index=True)
    thermal = frame[frame.domain.eq("rayleigh_benard")]
    for mode,rows in (("canonical",thermal[thermal.panel.eq("canonical")]),
                      ("stable",thermal[thermal.panel.eq("activity")&thermal.stratum.eq("stable")]),
                      ("transition",thermal[thermal.panel.eq("activity")&thermal.stratum.eq("transition")])):
        group = rows.groupby(["arm","lead","file"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert group.index.tolist()==list(range(1,21)) and set(display)<=set(group.columns)
        render(group,display,OUT/f"convection_{mode}_480")
        curves.append(group.reset_index().assign(scope=mode))
    pd.concat(curves,ignore_index=True).to_csv(OUT/"curves.csv",index=False)
    for f in OUT.glob("*.png"):
        with Image.open(f) as im:
            assert im.size==(1500,600)
    save(OUT,inputs=receipts,code=digest(HERE/"score_activity_dose.py"),seeds=SEEDS,
         independent_files="original archive file",new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
