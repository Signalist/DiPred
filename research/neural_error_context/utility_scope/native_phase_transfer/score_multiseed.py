"""Aggregate risk across independently fitted seeds with original-file pairing."""

from phase_regime_data import ROOT

import numpy as np
import pandas as pd
from PIL import Image

from analyze_alignment import render
from audit_coverage import OUT as COVERAGE
from dependence_check import OUT as CONTROLS
from fit_phase import OUT, STEPS, points, save, trusted
from kinematics_data import digest
from score_phase import DISPLAY, KEY, add_groups, estimate, pairs, within_file_interaction

SCORES = ROOT/"replication"
SEEDS = (42,7,109)
ACTIVE = ("aligned","history_only","same_weights_shifted_phase","same_weights_history_phase",
          "same_weights_matched_motion","aligned_mean_only","aligned_dynamic_only","frozen_point","prior_final")
STATS = ("mse","dynamic","mean_field","lag1","lag4","first","early5","late5","fluct_corr",
         "fluctuation","target_fluctuation")


def average(data):
    keys = [*KEY,"phase","stratum","arm","checkpoint"]
    assert data.groupby(keys).seed.nunique().eq(len(SEEDS)).all()
    values = [c for c in STATS if c in data]
    return data.groupby(keys)[values].mean().reset_index()


def plots(rows,dest):
    fig = dest/"figures"
    fig.mkdir(exist_ok=True)
    curves = []
    for step in STEPS:
        view = rows[rows.checkpoint.isin((0,step))]
        names = ["domain","panel","rate"]
        for (domain,panel,rate),part in view.groupby(names):
            scores = part.groupby(["arm","lead","file"]).mse.mean()
            table = scores.groupby(level=["arm","lead"]).mean().unstack("arm")
            assert len(table)==20 and table.notna().all().all()
            render(table,DISPLAY,fig/f"{domain}_{panel}_rate{rate}_step{step}")
            curves.append(table.reset_index().assign(domain=domain,panel=panel,rate=rate,checkpoint=step))
    pd.concat(curves,ignore_index=True).to_csv(fig/"curves.csv",index=False)
    files = list(fig.glob("*.png"))
    assert len(files)==16
    for f in files:
        with Image.open(f) as pic:
            assert pic.size==(1500,600)
    save(fig,code=digest(ROOT/"score_multiseed.py"),seeds=list(SEEDS))


def components(base,extra,known,out):
    merged = pd.concat((base[base.arm.isin(ACTIVE)],extra),ignore_index=True)
    core = add_groups(average(merged),known)
    rng = np.random.default_rng(38156)
    output = []
    for role,d in (("all",core),("native_wins",core[core.native_wins]),("history_wins",core[~core.native_wins])):
        for step in STEPS:
            active = d[d.checkpoint.isin((0,step))]
            groups = ("domain","panel","rate")
            for tag,t in active.groupby(list(groups)):
                a = {key:g.groupby("file")[list(STATS)].mean() for key,g in t.groupby("arm")}
                for arm in ACTIVE[1:-2]:
                    for ref in ("aligned","frozen_point") if arm!="history_only" else ("aligned","frozen_point","prior_final"):
                        for m in STATS[:8]:
                            result = pairs(a[arm],a[ref],m,rng)
                            if result:
                                output.append(dict(zip(groups,tag),scope=role,checkpoint=step,
                                                   arm=arm,reference=ref,metric=m,**result))
    table = pd.DataFrame(output)
    table.to_csv(out/"dependence.csv",index=False)
    return table


def main():
    SCORES.mkdir(exist_ok=True)
    known = pd.read_csv(COVERAGE/"case_risks.csv.gz").query('phase=="development"')
    all_windows,all_physical,controls,refs = [],[],[],{}
    for seed in SEEDS:
        fit,abl = OUT/str(seed),CONTROLS/str(seed)
        trusted(fit,"windows.csv.gz")
        trusted(abl,"physical_leads.csv.gz")
        all_windows.append(pd.read_csv(fit/"windows.csv.gz"))
        raw = pd.read_csv(fit/"physical_leads.csv.gz")
        all_physical.append(raw[raw.arm.isin(DISPLAY)])
        controls.append(points(pd.read_csv(abl/"physical_leads.csv.gz")))
        refs[seed] = dict(fit=digest(fit/"receipt.json"),control=digest(abl/"receipt.json"))
    source = pd.concat(all_windows,ignore_index=True)
    mean = add_groups(average(source),known)
    mean.to_csv(SCORES/"mean_seed_windows.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    rank = estimate(mean,SCORES)
    within_file_interaction(mean,SCORES)
    physical = pd.concat(all_physical,ignore_index=True)
    group = [*KEY,"arm","checkpoint","lead"]
    assert physical.groupby(group).seed.nunique().eq(len(SEEDS)).all()
    point = physical.groupby(group,as_index=False).mse.mean()
    plots(point,SCORES)
    result = components(source,pd.concat(controls,ignore_index=True),known,SCORES)
    save(SCORES,code=digest(ROOT/"score_multiseed.py"),sources=refs,figure_receipt=digest(SCORES/"figures"/"receipt.json"),
         inference_combination=False,new_native_denoises=0,new_confirmation_opened=0)
    print(rank.query('scope=="all" and checkpoint==480 and metric=="mse" and reference in ("frozen_point","prior_final","shifted_phase","history_phase","matched_motion")')[
        ["domain","panel","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False))
    print(result.query('scope=="all" and checkpoint==480 and metric=="mse" and arm in ("history_only","aligned_mean_only","aligned_dynamic_only")')[
        ["domain","panel","arm","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    main()
