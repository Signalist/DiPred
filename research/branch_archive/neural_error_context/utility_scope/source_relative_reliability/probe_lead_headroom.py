"""Measure the offline value of physically later-varying forecast reliance."""

from pathlib import Path

import numpy as np
import pandas as pd

from build_relative_source import HERE, OUT as SOURCE
from fit_phase import GZIP, save, trusted
from kinematics_data import digest
from score_phase import pairs

OUT = HERE/"lead_headroom"


def coef(v):
    return (v.alignment/v.energy.clip(lower=1e-20)).clip(lower=0,upper=1)


def run():
    OUT.mkdir(exist_ok=True)
    trusted(SOURCE,"development.csv.gz")
    leads = pd.read_csv(SOURCE/"development.csv.gz",low_memory=False)
    case = ["domain","panel","file","input_sha256"]
    keys = [*case,"block"]
    base = leads.assign(block=(leads.lead-1)//5)
    assert base.groupby(case).lead.nunique().eq(20).all()
    values = ["alignment","energy","basis_error"]
    raw = base.groupby(keys)[values].mean().reset_index()
    whole = raw.groupby(case)[values].mean()
    whole_coef = coef(whole).reindex(raw.set_index(case).index).to_numpy()
    choices = {"history":np.zeros(len(raw)),"native":np.ones(len(raw)),"whole_oracle":whole_coef,
               "block_oracle":coef(raw).to_numpy()}
    result = []
    for name,w in choices.items():
        risk = raw.basis_error-2*w*raw.alignment+w*w*raw.energy
        result.append(raw[keys].assign(mode=name,risk=risk,weight=w))
    q = pd.concat(result,ignore_index=True)
    q.to_csv(OUT/"offline_block_risks.csv.gz",index=False,compression=GZIP)
    matrix = q.pivot(index=keys,columns="mode",values="risk")
    assert (matrix.block_oracle<=matrix.whole_oracle+1e-12).all()
    rng = np.random.default_rng(734073)
    by = ["domain","panel","block"]
    report = []
    for group,d in q.groupby(by):
        cols = d.groupby(["mode","file"]).risk.mean().unstack("mode")
        for ref in ("history","native","whole_oracle"):
            rec = pairs(cols[["block_oracle"]].rename(columns={"block_oracle":"risk"}),cols[[ref]].rename(columns={ref:"risk"}),"risk",rng)
            report.append(dict(zip(by,group),ref=ref,**rec))
    f = q.groupby(["domain","panel","file","mode"]).risk.mean().unstack("mode")
    for group,d in f.groupby(level=["domain","panel"]):
        d = d.droplevel(["domain","panel"])
        for ref in ("history","native","whole_oracle"):
            rec = pairs(d[["block_oracle"]].rename(columns={"block_oracle":"risk"}),d[[ref]].rename(columns={ref:"risk"}),"risk",rng)
            report.append(dict(domain=group[0],panel=group[1],block=-1,ref=ref,**rec))
    result = pd.DataFrame(report)
    result.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=digest(Path(__file__)),source=digest(SOURCE/"receipt.json"),offline_truth_only=True,
         new_native_denoises=0,new_confirmation_opened=0)
    print(result.query('block==-1 and domain!="source"')[['domain','panel','ref','effect_pct','group_lo','group_hi']].round(4).to_string(index=False))


if __name__=="__main__":
    run()
