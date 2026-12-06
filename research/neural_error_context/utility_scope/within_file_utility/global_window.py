"""Run the matched correction with exact complete-window risk supervision."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from analyze_alignment import paired, render
from fit_utility import HERE, SCREEN, fit_arm, restore, risk_loss
from history_basis import native_defaults
from kinematics_data import device, digest
from local_data import load_pool, sample_scale
from rank_utility import compare, mean_square
from readout_data import FIT, VALID
from score_calibrator import METRICS
from score_directions import IDS
from score_utility import DISPLAY, GROUP, evaluate
from utility_data import schedule
from utility_model import ARMS


NEW = ("global_within","global_cross")
ORIGINS = dict(zip(NEW,("within_file","cross_file")))
ROOT = HERE/"global_window"
SEED = 42


@torch.no_grad()
def true_global(h,c,q,y,scale):
    fixed = mean_square(h-y)[:,None]
    other = torch.stack((mean_square(q-y),mean_square(c-y)),1)
    return (fixed-other)/(fixed+other+scale**2)


def objective(arm, output, target):
    return risk_loss(ORIGINS[arm],output.mean((2,3,4)),target)


def train(path):
    data,table,identity = load_pool(FIT)
    scale = float(sample_scale(data["x"]).median())
    draws = schedule(table,900,SEED)
    out = path/str(SEED)
    out.mkdir(parents=True,exist_ok=True)
    info = dict(roles=identity,origins=digest(SCREEN/"42/training_pairs.csv.gz"),
                target="exact_full_window_physical_utility",target_code=digest(Path(__file__)),windows=len(table))
    for arm in NEW:
        fit_arm(data,draws,arm,scale,SEED,out,info,target=true_global,objective=objective)
        a = json.loads((out/f"{arm}.json").read_text())
        b = json.loads((SCREEN/"42"/f"{ORIGINS[arm]}.json").read_text())
        assert all(a[k]==b[k] for k in ("draws","trainable","updates","scale"))


def report(new, prior, path):
    raw = new[~new.arm.eq("fixed")]
    key = [*IDS,"anchor","seed","lead"]
    d = new[new.arm.eq("fixed")].merge(prior[prior.arm.eq("fixed")][key+["mse"]],
                                      on=key,validate="one_to_one")
    assert len(d)==372*2*20 and (d.mse_x-d.mse_y).abs().max()<2e-9
    raw.to_csv(path/"physical_leads.csv.gz",index=False)
    full = pd.concat((raw,prior),ignore_index=True)
    stats = ["mse","mean_field","dynamic","lag1","lag4","dot","energy"]
    file = full.groupby(GROUP)[stats].mean()
    for name,sel in (("first",full.lead.eq(1)),("early5",full.lead.le(5)),("late5",full.lead.ge(16))):
        file[name] = full[sel].groupby(GROUP).mse.mean()
    file = file.reset_index()
    file[file.arm.isin(NEW)].to_csv(path/"files.csv",index=False)
    result = []
    compare_to = ("fixed",*ARMS,*NEW,"ordinary_logit","strong_state_history","strong_H","adapt_matrix",
                  "native","simple_refit","strong_direct")
    for (anchor,domain),block in file.groupby(["anchor","domain"]):
        for arm in NEW:
            for ref in sorted((set(compare_to)&set(block.arm))-{arm}):
                for metric in METRICS:
                    fit = paired(block[block.arm.isin((arm,ref))],metric,"arm",arm,ref)
                    if fit:
                        result.append(dict(anchor=anchor,domain=domain,arm=arm,reference=ref,metric=metric,**fit))
    pd.DataFrame(result).to_csv(path/"paired.csv",index=False)
    show = {**DISPLAY,"global_within":"Global utility within file","global_cross":"Global utility across files"}
    v = full.groupby([*GROUP,"lead"]).mse.mean()
    curves = v.groupby(level=["anchor","domain","rate","arm","lead"]).mean().reset_index()
    curves.to_csv(path/"curves.csv",index=False)
    for (anchor,domain,rate),part in curves.groupby(["anchor","domain","rate"]):
        if domain in ("source","numerical_cylinder","rayleigh_benard"):
            keep = ("native","fixed","point","within_file",*NEW)
            table = part[part.arm.isin(keep)].pivot(index="lead",columns="arm",values="mse")
            render(table,{name:show[name] for name in keep},path/f"{anchor}_{domain}_r{rate}")


def score(path):
    fits = {k:restore(path,SEED,k) for k in NEW}
    dev,ids,info = load_pool(VALID)
    raw,s = evaluate(dev,ids,{k:v[0] for k,v in fits.items()},SEED)
    old = pd.read_csv(SCREEN/"scores/physical_leads.csv.gz",low_memory=False)
    report(raw,old,path)
    base,train_ids,_ = load_pool(FIT)
    compare(base,train_ids,dev,ids,s,fits[NEW[0]][0].scale,path)
    (path/"receipt.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)),seed=SEED,weights={k:f[1]["weights"] for k,f in fits.items()},
        immutable_score=digest(SCREEN/"scores/receipt.json"),development=info,windows=len(ids),
        new_denoises=0,independent_confirmation_opened=0,
    ),indent=2)+"\n")
    print("Checked exact-risk supervision and matched correction scores on 372 held windows.")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT)
    p.add_argument("--phase",choices=("all","fit","score"),default="all")
    a = p.parse_args()
    device()
    native_defaults()
    if a.phase in ("all","fit"):
        train(a.output)
    if a.phase in ("all","score"):
        score(a.output)
