"""Compare registered physical forecasts and matched within-file winner strata."""

from phase_regime_data import ARMS, ROOT

import argparse

import numpy as np
import pandas as pd
from PIL import Image

from analyze_alignment import render
from audit_coverage import OUT as COVERAGE, write
from fit_phase import OUT, STEPS, trusted
from kinematics_data import digest

METRICS = ("mse","first","early5","late5","dynamic","mean_field","lag1","lag4")
KEY = ["panel","role","domain","file","member","origin","rate"]
COMPARE = ("frozen_point","native","strict_history","simple_refit","strong_direct","prior_final",
           "ordinary_logit","ordinary_ridge","fforma6","empirical","shifted_phase","history_phase","matched_motion")
DISPLAY = {"native":"Native DiPred","strict_history":"Strict history","simple_refit":"SimpleRes",
           "strong_direct":"Strong direct","prior_final":"Prior strong point","frozen_point":"Fixed source-selected point",
           "aligned":"Aligned phase + observed error","shifted_phase":"Shifted Native phase",
           "history_phase":"Energy-matched history phase","matched_motion":"Energy-matched observed motion"}


def choice_file(rows):
    lab = ["domain","panel","rate"]
    rank = rows.groupby([*lab,"file"]).native_wins.agg(["min","max"]).reset_index()
    return rank.assign(reverses=rank["min"].ne(rank["max"])).drop(columns=["min","max"])


def add_groups(source,known):
    meta = known.set_index(KEY)[["native_wins","native_wins_over_anchor"]]
    assert not meta.index.duplicated().any()
    result = source.merge(meta.reset_index(),on=KEY,validate="many_to_one")
    assert len(result)==len(source)
    rank = choice_file(known)
    merged = result.merge(rank,on=["domain","panel","rate","file"],validate="many_to_one")
    return merged


def pairs(a,b,metric,rng):
    common = a.join(b,on="file",how="inner",rsuffix="_comp")
    u,v = [common[k].to_numpy() for k in (metric,metric+"_comp")]
    assert len(u)==len(v) and (v>=0).all()
    if not len(v) or v.mean()<=1e-15:
        return {}
    effect = 100*(1-u.mean()/v.mean())
    intervals = [np.nan,np.nan]
    if len(u)>=3:
        pick = rng.integers(0,len(u),size=(3500,len(u)))
        gain = 100*(1-u[pick].mean(1)/v[pick].mean(1).clip(min=1e-15))
        intervals = np.quantile(gain,[.025,.975])
    return dict(candidate_mse=u.mean(),reference_mse=v.mean(),effect_pct=effect,
                group_lo=intervals[0],group_hi=intervals[1],files=len(u))


def estimate(rows,out):
    rng = np.random.default_rng(6512)
    seen = []
    absolute_rows = []
    base = ["domain","panel","rate"]
    groups = [
        ("all",rows),("native_wins",rows[rows.native_wins]),("history_wins",rows[~rows.native_wins]),
        ("reversal_native_wins",rows[rows.reverses & rows.native_wins]),
        ("reversal_history_wins",rows[rows.reverses & ~rows.native_wins]),
        ("native_beats_frozen",rows[rows.native_wins_over_anchor]),
        ("transition",rows[rows.stratum.eq("transition")]),("stable",rows[rows.stratum.eq("stable")]),
    ]
    values = [*METRICS,"fluctuation","target_fluctuation","fluct_corr"]
    for scope,data in groups:
        for step in STEPS:
            active = data[data.checkpoint.isin((0,step))]
            for tag,region in active.groupby(base):
                fields = {name:group.groupby("file")[values].mean() for name,group in region.groupby("arm")}
                params = dict(zip(base,tag),scope=scope,checkpoint=step)
                for arm,q in fields.items():
                    absolute_rows.append(dict(**params,arm=arm,files=len(q),**q.mean().to_dict()))
                if "aligned" not in fields:
                    continue
                for ref in COMPARE:
                    if ref not in fields:
                        continue
                    for metric in METRICS:
                        x = pairs(fields["aligned"],fields[ref],metric,rng)
                        if x:
                            seen.append(dict(**params,arm="aligned",reference=ref,metric=metric,**x))
    a = pd.DataFrame(seen)
    a.to_csv(out/"paired.csv",index=False)
    pd.DataFrame(absolute_rows).to_csv(out/"absolute.csv",index=False)
    return a


def within_file_interaction(rows,out):
    # Both winner classes must occur in the same original file.
    d = rows[rows.reverses & rows.arm.isin(ARMS)]
    keys = ["domain","panel","rate","checkpoint"]
    rng = np.random.default_rng(3135)
    stats = []
    for info,region in d.groupby(keys):
        p = region.groupby(["file","arm","native_wins"]).mse.mean().unstack(["arm","native_wins"])
        assert p.notna().all().all(),info
        for arm in ("shifted_phase","history_phase","matched_motion"):
            cols = ["aligned",arm]
            if not set(cols)<=set(p.columns.get_level_values("arm")):
                continue
            winner = 100*(1-p[("aligned",True)]/p[(arm,True)])
            loser = 100*(1-p[("aligned",False)]/p[(arm,False)])
            change = (winner-loser).to_numpy()
            lo,hi = [np.nan]*2
            if len(p)>=3:
                ix = rng.integers(0,len(p),size=(3500,len(p)))
                lo,hi = np.quantile(change[ix].mean(1),[.025,.975])
            stats.append(dict(zip(keys,info),reference=arm,files=len(p),native_win_pct=winner.mean(),
                              history_win_pct=loser.mean(),difference_pp=change.mean(),group_lo=lo,group_hi=hi))
    pd.DataFrame(stats).to_csv(out/"interaction.csv",index=False)


def write_curves(raw,out):
    keys = ["domain","panel","rate"]
    curves = []
    for step in STEPS:
        select = raw[raw.checkpoint.isin((0,step)) & raw.arm.isin(DISPLAY)]
        scores = select.groupby([*keys,"file","arm","lead"]).mse.mean()
        point = scores.groupby(level=[*keys,"arm","lead"]).mean()
        for (domain,panel,rate),part in point.groupby(level=keys):
            value = part.droplevel(keys).unstack("arm")
            assert set(value)==set(DISPLAY) and value.index.tolist()==list(range(1,21))
            render(value,DISPLAY,out/f"{domain}_{panel}_rate{rate}_step{step}")
            curves.append(value.reset_index().assign(domain=domain,panel=panel,rate=rate,checkpoint=step))
    pd.concat(curves,ignore_index=True).to_csv(out/"curves.csv",index=False)
    for f in out.glob("*.png"):
        with Image.open(f) as pic:
            assert pic.size==(1500,600),f


def main(seed):
    root = OUT/str(seed)
    out = root/"scores"
    out.mkdir(exist_ok=True)
    trusted(root,"windows.csv.gz")
    trusted(COVERAGE,"case_risks.csv.gz")
    known = pd.read_csv(COVERAGE/"case_risks.csv.gz").query('phase=="development"')
    windows = pd.read_csv(root/"windows.csv.gz")
    raw = pd.read_csv(root/"physical_leads.csv.gz")
    assert not raw.duplicated([*KEY,"arm","checkpoint","lead"]).any()
    got = raw.groupby([*KEY,"arm","checkpoint"]).lead.agg(["size","min","max"])
    assert got.eq({"size":20,"min":1,"max":20}).all().all()
    filled = add_groups(windows,known)
    score = estimate(filled,out)
    within_file_interaction(filled,out)
    write_curves(raw,out)
    write(out/"receipt.json",dict(source=digest(root/"receipt.json"),coverage=digest(COVERAGE/"receipt.json"),
                                  code=digest(ROOT/"score_phase.py"),products={p.name:digest(p) for p in out.iterdir() if p.name!="receipt.json"}))
    print(score.query('scope=="all" and checkpoint==480 and metric=="mse"')[
        ["domain","panel","rate","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=42)
    a = p.parse_args()
    main(a.seed)
