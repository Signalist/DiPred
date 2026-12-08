"""Attribute early physical errors to alignment, energy, and temporal coupling."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from block_data import assemble
from continuous_head import ContinuousHead,issue,prepare
from fit_continuous import HERE,OUT as FIT
from fit_dynamic import setup
from fit_phase import GZIP,save,trusted
from fit_shear_transfer import OUT as SCHEDULE
from kinematics_data import digest

OUT = HERE/"boundary_audit"
CASES = ("signed_parallel","signed_recurrent","boundary_parallel","motion_parallel")


def ms(v):
    return v.mean((1,3,4)).numpy()


def detail(rows,fields,a,delta,slow,arm,seed):
    target = fields["y"]
    error = target-a
    fast = delta-slow
    persistence = fields["x"][:,:,-1:].expand_as(target)
    const = (target-persistence).square()
    e = dict(selector_error=ms(error.square()),new_error=ms((error-delta).square()),persistence_error=ms(const),
             fast_alignment=ms(2*error*fast),slow_alignment=ms(2*error*slow),cross_energy=ms(2*fast*slow),
             fast_energy=ms(fast.square()),slow_energy=ms(slow.square()),gain=ms(error.square()-(error-delta).square()))
    np.testing.assert_allclose(e["fast_alignment"]+e["slow_alignment"]-e["fast_energy"]-e["slow_energy"]-e["cross_energy"],
                               e["gain"],atol=4e-8,rtol=2e-3)
    ids = ["domain","panel","phase","file","member","origin","input_sha256"]
    return [rows[ids].assign(seed=seed,arm=arm,lead=j+1,**{k:u[:,j] for k,u in e.items()}) for j in range(20)]


def summary(data):
    quantities = ["selector_error","new_error","persistence_error","fast_alignment","slow_alignment","cross_energy",
                  "fast_energy","slow_energy","gain"]
    strata = ("phase","domain","panel","arm")
    groups = dict(first=data.lead.eq(1),leads_2_5=data.lead.between(2,5),leads_6_20=data.lead.ge(6),whole=data.lead.gt(0))
    log = []
    for name,subset in groups.items():
        d = data[subset].groupby([*strata,"file"])[quantities].mean().groupby(level=list(strata)).mean()
        terms = d.assign(gain_pct=100*d.gain/d.selector_error)
        for col in quantities[3:]:
            terms[f"{col}_pct"] = 100*d[col]/d.selector_error
        log.append(terms.reset_index().assign(lead_group=name))
    report = pd.concat(log,ignore_index=True)
    report.to_csv(OUT/"summary.csv",index=False)
    return report


@torch.inference_mode()
def run(seeds,include_source):
    OUT.mkdir(exist_ok=True)
    source,held,alpha,_,identity = assemble()
    anchor = json.loads((SCHEDULE/"42"/"definition.json").read_text())["anchor"]
    books = [source,*held] if include_source else held
    entries,ids = [],{}
    for r,b,pts in books:
        p,_ = prepare(r,b,pts,alpha,anchor)
        for seed in seeds:
            base = FIT/str(seed)
            for name in CASES:
                fit = base/name
                trusted(fit,"step480.pt")
                ids[f"{seed}/{name}"] = digest(fit/"receipt.json")
                model = ContinuousHead(p.features.phase.shared.shape[1]).cuda().eval()
                model.load_state_dict(torch.load(fit/"step480.pt",map_location="cpu",weights_only=True))
                _,delta,slow = issue(model,p,name)
                entries.extend(detail(r,b,p.anchor.cpu(),delta,slow,name,seed))
    raw = pd.concat(entries,ignore_index=True)
    raw.to_csv(OUT/"physical_terms.csv.gz",index=False,compression=GZIP)
    result = summary(raw)
    save(OUT,code=digest(Path(__file__)),data=identity,fit=ids,seeds=seeds,include_source=include_source,
         new_native_denoises=0,new_confirmation_opened=0)
    v = result.query('lead_group=="first" and domain!="source" and arm in ("signed_parallel","boundary_parallel")')
    print(v[["phase","domain","panel","arm","gain_pct","fast_alignment_pct","slow_alignment_pct","fast_energy_pct",
             "slow_energy_pct","cross_energy_pct"]].round(4).to_string(index=False))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds",nargs="+",type=int,choices=(42,7,109),default=[42])
    cli.add_argument("--include-source",action="store_true")
    a = cli.parse_args()
    setup()
    run(a.seeds,a.include_source)
