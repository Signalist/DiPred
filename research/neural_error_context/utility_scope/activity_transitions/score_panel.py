"""Score all twenty measured leads and same-trajectory activity contrasts."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_alignment import render
from issue_panel import BANK, RESULT, load_panel
from kinematics_data import device, digest
from physical_metrics import rows as physical_rows
from revision_refs import ISSUED_REFS


METRICS = ("mse","dynamic","mean_field","lag1","lag4","first","early5","late5")
FILE = ["phase","domain","role","file","stratum","arm"]
PAIR = ["phase","domain","file","member","pair","stratum","arm"]
LABELS = dict(native="Native DiPred",simple_refit="SimpleRes refit",strong_direct="Strong direct",
              strong_state_history="Frozen history H",ordinary_logit="Ordinary combination",empirical="Empirical")
REFS = (*ISSUED_REFS,*BANK)


def compare(frame):
    rows = []
    for (phase,domain),group in frame.groupby(["phase","domain"]):
        for metric in METRICS:
            table = group.pivot(index="file",columns=["arm","stratum"],values=metric)
            n = len(table)
            draw = np.random.default_rng(2264).integers(n,size=(4000,n))
            for state in ("transition","stable"):
                for arm in REFS:
                    for ref in ("strong_state_history","ordinary_logit"):
                        if arm==ref:
                            continue
                        a,b = [table[(k,state)].to_numpy() for k in (arm,ref)]
                        relative = 100*(1-a[draw].mean(axis=1)/b[draw].mean(axis=1))
                        lo,hi = np.quantile(relative,[.025,.975])
                        rows.append(dict(phase=phase,domain=domain,stratum=state,arm=arm,reference=ref,
                                         metric=metric,files=n,gain=100*(1-a.mean()/b.mean()),lower=lo,upper=hi))
    return pd.DataFrame(rows)


def physical(table,data,dest):
    rows = []
    for offset in range(0,len(table),12):
        section = slice(offset,offset+12)
        tags = table.iloc[section].to_dict("records")
        y,h = data["y"][section],data["strong_state_history"][section]
        for arm in REFS:
            rows.extend(physical_rows(tags,arm,data[arm][section],y,h))
    raw = pd.DataFrame(rows)
    assert len(raw)==len(table)*len(REFS)*20
    assert not raw.duplicated(["pair","stratum","arm","lead"]).any()
    assert raw.groupby(["pair","stratum","arm"]).lead.nunique().eq(20).all()
    raw.to_csv(dest/"physical_leads.csv.gz",index=False)
    metrics = ["mse","mean_field","dynamic","lag1","lag4","fluctuation","fluct_corr","target_fluctuation"]
    f = raw.groupby(PAIR)[metrics].mean()
    for name,mask in (("first",raw.lead.eq(1)),("early5",raw.lead.le(5)),("late5",raw.lead.ge(16))):
        f[name] = raw[mask].groupby(PAIR).mse.mean()
    windows = f.reset_index()
    windows.to_csv(dest/"window_metrics.csv.gz",index=False)
    files = windows.groupby(["phase","domain","file","stratum","arm"])[list(f.columns)].mean().reset_index()
    files.to_csv(dest/"file_metrics.csv",index=False)
    files.groupby(["phase","domain","arm","stratum"])[list(f.columns)].mean().to_csv(dest/"absolute.csv")
    compare(files).to_csv(dest/"direct_paired.csv",index=False)
    curves = raw.groupby(FILE+["lead"]).mse.mean()
    curves = curves.groupby(level=["phase","domain","stratum","arm","lead"]).mean().reset_index()
    curves.to_csv(dest/"lead_curves.csv",index=False)
    for (phase,domain,stratum),g in curves.groupby(["phase","domain","stratum"]):
        if phase=="development":
            tab = g[g.arm.isin(LABELS)].pivot(index="lead",columns="arm",values="mse")
            assert len(tab)==20 and tab.notna().all().all()
            render(tab,LABELS,dest/f"{domain}_{stratum}")
    return len(raw)


def main(a):
    device()
    table,data,info = load_panel(a.output)
    rows = physical(table,data,a.output)
    (a.output/"score.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)),panel_cache=info["cache_sha"],original_windows=len(table),rows=rows,
        rank_independent_original_files=int(table.groupby(["phase","domain","file"]).ngroups),
        new_native_denoises=0,confirmed_original_files_opened=0,
    ),indent=2)+"\n")
    print("Scored",rows,"actual twenty-lead physical rows and retained each registered pair.",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=RESULT)
    main(p.parse_args())
