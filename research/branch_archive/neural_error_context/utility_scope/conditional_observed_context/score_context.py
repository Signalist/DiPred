"""Score complete held forecast trajectories by paired original files."""

from context_data import ROOT
from fit_parity import ARMS as PARITY, STAGES
from fit_value_reader import ARMS as READERS, OUT as VALUE

import numpy as np
import pandas as pd
from PIL import Image

from analyze_alignment import render
from fit_phase import points, save, trusted
from kinematics_data import digest
from score_phase import pairs

GROUP = ["domain","panel","rate"]
IDS = ["role","file","member","origin"]
METRICS = ["mse","first","early5","late5","mean_field","dynamic","lag1","lag4","fluctuation","fluct_corr"]
DISPLAY = {"native":"Native DiPred","simple_refit":"SimpleRes","strong_direct":"Strong direct",
           "frozen_point":"Fixed ridge","strict_history":"Strict history","signed_context":"Signed utility",
           "magnitude":"Magnitude utility","source_constant":"Fixed source coefficient","odd_aligned":"Odd aligned",
           "odd_displaced":"Odd displaced","even_aligned":"Even aligned","prior_aligned":"Previous signed head"}
RISK_REFERENCES = ["all_motion","all_signed","source_constant","magnitude","displaced_context"]
PARITY_REFERENCES = ["native","simple_refit","strong_direct","prior_final","strict_history","empirical","fforma6",
                     "frozen_point","odd_displaced","even_aligned","odd_response_removed","prior_aligned","prior_motion"]


def comparisons(rows,metrics,arms,references,groups):
    rng = np.random.default_rng(4013)
    report = []
    for tag,group in rows.groupby(groups):
        p = {name:part.groupby("file")[metrics].mean() for name,part in group.groupby("arm")}
        for arm in arms:
            if arm not in p:
                continue
            for reference in references:
                if reference not in p or reference==arm:
                    continue
                for k in metrics:
                    if k=="fluct_corr":
                        continue
                    values = pairs(p[arm],p[reference],k,rng)
                    if values:
                        report.append(dict(zip(groups,tag),arm=arm,reference=reference,metric=k,**values))
    return pd.DataFrame(report)


def by_seed(table):
    return pd.concat((table.assign(seed=table.seed.astype(str)),table.assign(seed="mean_seed")),ignore_index=True)


def risk_audit(out):
    trusted(VALUE,"window_risks.csv.gz")
    raw = pd.read_csv(VALUE/"window_risks.csv.gz")
    group = ["phase",*GROUP,"file"]
    block = raw[raw.phase.eq("development")].groupby(group).native_wins.agg(["min","max"])
    reversing = block[block["min"].ne(block["max"])].index
    reversal = pd.MultiIndex.from_frame(raw[group]).isin(reversing)
    splits = {
        "all":raw, "native_wins":raw[raw.native_wins.eq(True)], "history_wins":raw[raw.native_wins.eq(False)],
        "reversal_native":raw[reversal & raw.native_wins.eq(True)],
        "reversal_history":raw[reversal & raw.native_wins.eq(False)],
    }
    tables = []
    for scope,tab in splits.items():
        tables.append(comparisons(by_seed(tab),["mse"],(*READERS,"offline_oracle","source_constant"),
                                  RISK_REFERENCES,["phase",*GROUP,"seed"]).assign(scope=scope))
    pd.concat(tables,ignore_index=True).to_csv(out/"utility_pairs.csv",index=False)
    cols = ["mse","coefficient","gain","gain_mean","gain_dynamic","gain_first5","gain_last5"]
    original = by_seed(raw).groupby(["phase",*GROUP,"seed","arm","file"])[cols].mean()
    original.to_csv(out/"utility_files.csv")
    original.groupby(level=["phase",*GROUP,"seed","arm"]).mean().to_csv(out/"utility_absolute.csv")


def physical(folder,out,name,arms,references,stages):
    trained = trusted(folder,"physical_leads.csv.gz")
    raw = pd.read_csv(folder/"physical_leads.csv.gz")
    key = [*GROUP,*IDS,"arm","checkpoint","seed"]
    assert raw.groupby(key).lead.agg(["size","min","max","nunique"]).eq(
        {"size":20,"min":1,"max":20,"nunique":20}).all().all()
    windows = points(raw)
    windows.to_csv(out/f"{name}_windows.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    curves,scores,absolute = [],[],[]
    labels = {k:v for k,v in DISPLAY.items() if k in set(raw.arm)}
    for stage in stages:
        w = by_seed(windows[windows.checkpoint.isin((0,stage))])
        s = comparisons(w,METRICS,arms,references,[*GROUP,"seed"])
        scores.append(s.assign(checkpoint=stage))
        per_file = w.groupby([*GROUP,"seed","arm","file"])[METRICS].mean()
        absolute.append(per_file.groupby(level=[*GROUP,"seed","arm"]).mean().reset_index().assign(checkpoint=stage))
        leads = raw[raw.checkpoint.isin((0,stage))]
        points_lead = leads.groupby([*GROUP,"file","arm","lead"]).mse.mean().groupby(level=[*GROUP,"arm","lead"]).mean()
        for loc,part in points_lead.groupby(level=GROUP):
            d,p,r = loc
            wide = part.droplevel(GROUP).unstack("arm")
            render(wide,labels,out/f"{name}_{d}_{p}_rate{r}_step{stage}")
            curves.append(part.rename("mse").reset_index().assign(checkpoint=stage))
    pd.concat(curves,ignore_index=True).to_csv(out/f"{name}_curves.csv",index=False)
    result = pd.concat(scores,ignore_index=True)
    result.to_csv(out/f"{name}_paired.csv",index=False)
    pd.concat(absolute,ignore_index=True).to_csv(out/f"{name}_absolute.csv",index=False)
    return trained


def run():
    chart = ROOT/"scores"
    chart.mkdir(exist_ok=True)
    risk_audit(chart)
    physical(VALUE/"replay",chart,"value",READERS,[*RISK_REFERENCES,"frozen_point","prior_final"],(0,))
    physical(ROOT/"parity",chart,"parity",("odd_aligned",),PARITY_REFERENCES,STAGES)
    for f in chart.glob("*.png"):
        with Image.open(f) as pic:
            assert pic.size==(1500,600)
    save(chart,code=digest(ROOT/"score_context.py"),value=digest(VALUE/"receipt.json"),
         parity=digest(ROOT/"parity"/"receipt.json"),replay=digest(VALUE/"replay"/"receipt.json"))


if __name__=="__main__":
    run()
