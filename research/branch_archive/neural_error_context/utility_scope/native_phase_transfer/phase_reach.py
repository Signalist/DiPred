"""Separate signed phase reach from transferable source-calibrated coefficients."""

from phase_regime_data import ROOT, load, pool, level

import numpy as np
import pandas as pd
import torch

from audit_coverage import OUT as COVERAGE, write
from fit_phase import trusted
from history_basis import native_defaults
from kinematics_data import device, digest
from score_directions import IDS

OUT = ROOT/"phase_reach"
ARMS = ("native_extra","shifted_extra","history_axis")
AXES = (1,2)
FIELD_AXES = (1,2,3,4)


def sphere(x):
    return x/x.square().mean(AXES,keepdim=True).sqrt().clamp_min(1e-8)


def remove(x,h):
    return x-(x*h).mean(AXES,keepdim=True)*h


@torch.inference_mode()
def raw_moments(metadata,values,anchor):
    table = []
    for j in range(0,len(metadata),24):
        sl = slice(j,j+24)
        old,obs,p = (pool(values[k][sl].cuda().double()) for k in ("strict_history","native",anchor))
        truth = values["y"][sl].cuda().double()
        fixed = values[anchor][sl].cuda().double()
        e = pool(truth)-p
        e = e-level(e)
        n,h = obs-level(obs),old-level(old)
        term = sphere(h)
        a,b = [remove(f,term) for f in (n,n.roll(7,dims=2))]
        active = torch.stack([z.square().mean(AXES,keepdim=True)>1e-16 for z in (a,b,h)]).all(0)
        a,b,base = (sphere(z)*active for z in (a,b,h))
        amp = n.square().mean(AXES,keepdim=True).sqrt()
        torch.testing.assert_close(a.square().mean(AXES),b.square().mean(AXES),rtol=5e-8,atol=5e-8)
        exact = (truth-fixed).square().mean(FIELD_AXES)
        shift = (truth-fixed)-(truth-fixed).mean(2,keepdim=True)
        dynamic = shift.square().mean(FIELD_AXES)
        keys = metadata.iloc[sl][["phase","panel",*IDS]].reset_index(drop=True)
        for arm,d in zip(ARMS,(a,b,base)):
            dot = (e*d).mean(AXES,keepdim=True)
            field = amp*d
            vals = dict(risk=exact,dynamic=dynamic,oracle=dot.square().mean(FIELD_AXES),
                        twice_align=(2*e*field).mean(FIELD_AXES),power=field.square().mean(FIELD_AXES),
                        positive_oracle=dot.clamp_min(0).square().mean(FIELD_AXES))
            table.append(keys.assign(arm=arm,**{k:v.cpu().numpy() for k,v in vals.items()}))
    return pd.concat(table,ignore_index=True)


def infer(raw):
    fit = raw[raw.phase.eq("fit")]
    stats = fit.groupby(["domain","arm","file"])[["twice_align","power"]].mean().groupby(level=[0,1]).mean()
    stats["slope"] = (stats.twice_align/(2*stats.power.clip(lower=1e-17))).clip(-2,2)
    augmented = raw.merge(stats.slope.reset_index(),on=["domain","arm"],validate="many_to_one")
    augmented["physical_change"] = augmented.slope*augmented.twice_align-augmented.slope.pow(2)*augmented.power
    augmented["correction_risk"] = augmented.risk-augmented.physical_change
    augmented["native_nominal_unit_positive"] = augmented.twice_align>augmented.power
    return augmented,stats


def summarize(raw):
    metrics = ["risk","dynamic","oracle","positive_oracle","twice_align","power","physical_change",
               "native_nominal_unit_positive"]
    rows = []
    for name,g in (("all",raw),("native_wins",raw[raw.native_wins]),
                   ("history_wins",raw[~raw.native_wins]),("native_beats_frozen",raw[raw.native_wins_over_anchor])):
        dims = ["phase","domain","panel","rate","arm"]
        f = g.groupby([*dims,"file"])[metrics].mean()
        avg = f.groupby(level=dims).mean()
        counts = f.groupby(level=dims).size()
        rows.append(avg.assign(scope=name,files=counts,oracle_pct=100*avg.oracle/avg.risk,
                               linear_gain_pct=100*avg.physical_change/avg.risk).reset_index())
    return pd.concat(rows,ignore_index=True)


def run():
    OUT.mkdir(exist_ok=True)
    fixed = trusted(COVERAGE,"case_risks.csv.gz")
    rows,fields,_,ids = load()
    risk = pd.read_csv(COVERAGE/"case_risks.csv.gz")
    row_keys = ["phase","panel",*IDS]
    raw = raw_moments(rows,fields,fixed["anchor"])
    raw = raw.merge(risk[row_keys+["native_wins","native_wins_over_anchor"]],on=row_keys,validate="many_to_one")
    raw,fit = infer(raw)
    raw.to_csv(OUT/"window_moments.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    fit.to_csv(OUT/"source_slopes.csv")
    summary = summarize(raw)
    summary.to_csv(OUT/"summary.csv",index=False)
    write(OUT/"receipt.json",dict(code=digest(ROOT/"phase_reach.py"),protocol=digest(ROOT/"PHASE_REACH.md"),
        coverage=digest(COVERAGE/"receipt.json"),data=ids,offline_projection_only=True,new_native_denoises=0,
        products={p.name:digest(p) for p in OUT.iterdir() if p.name!="receipt.json"}))
    print(summary.query('phase=="development" and scope=="all"')[
        ["domain","panel","arm","oracle_pct","linear_gain_pct"]].round(4).to_string(index=False))


if __name__=="__main__":
    device()
    native_defaults()
    run()
