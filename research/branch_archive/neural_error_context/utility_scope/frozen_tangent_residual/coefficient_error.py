"""Locate the gap between signed coefficient estimates and equal-rank residual room."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fit_frozen import HERE, OUT, prepare, restore
from flow import configure
from frozen_inputs import load_activity, load_registered
from history_basis import XOnlyCenter
from kinematics_data import device, digest
from projected_phase import slices
from readout_data import VALID
from episode_data import Support
from state_data import Native


RESULT=HERE/"coefficient_diagnosis"


def diagnose(g,dot,power):
    goal=(dot/power.clamp_min(1e-14)).clamp(-2.5,2.5)
    flat=lambda v: v.flatten(1).mean(1)
    utility=lambda a: 2*dot*a-power*a.square()
    full=utility(goal).clamp_min(0)
    exact_sign=(g.sign()==dot.sign())&(goal.abs()>0)
    sampled_sign=flat(full*exact_sign)
    gain=flat(utility(g))
    local=flat(full)
    inprod=flat(g*dot)
    mag=flat(g.square()*power)
    shared=inprod.clamp_min(0).square()/mag.clamp_min(1e-15)
    learned_sign=flat((g.abs()>0).float()*(power>0))
    return torch.stack((gain,local,sampled_sign,shared,flat(power*goal.square()),mag,inprod,learned_sign),dim=1)


@torch.no_grad()
def compare(pool,index,prepared,models):
    raw=[]
    for key,(net,p) in models.items():
        anchor,arm=key
        view=prepared[key]
        for s in slices(len(index),batch=20):
            dot,energy=view["stat"][s].unbind(1)
            y=pool["y"][s]
            base=pool[anchor][s]
            e=y-base
            mse=e.square().flatten(1).mean(1)
            dyn=(e-e.mean(2,keepdim=True)).square().flatten(1).mean(1)
            predicted=net(view["f"][s])
            for kind,estimate in (("learned",predicted),("constant",torch.full_like(predicted,p["train_constant"]))):
                metrics=diagnose(estimate,dot,energy)
                names=("realized","oracle","oracle_keep_sign","oracle_global_amplitude","oracle_energy","estimated_energy",
                       "alignment","sign_coverage")
                tags=index.iloc[s].to_dict("records")
                stats=torch.cat((mse[:,None],dyn[:,None],metrics),dim=1).tolist()
                raw.extend(dict(t,anchor=anchor,arm=arm,coefficient=kind,**dict(zip(("mse","dynamic",*names),v)))
                           for t,v in zip(tags,stats))
    return pd.DataFrame(raw)


def publish(x,path):
    values=["mse","dynamic","realized","oracle","oracle_keep_sign","oracle_global_amplitude",
            "oracle_energy","estimated_energy","alignment","sign_coverage"]
    keys=["domain","file","stratum","anchor","arm","coefficient"]
    t=x.groupby(keys)[values].mean().groupby(level=[0,2,3,4,5]).mean().reset_index()
    for k in ("realized","oracle","oracle_keep_sign","oracle_global_amplitude"):
        t[k+"_full_pct"]=t[k]/t.mse*100
        t[k+"_dynamic_pct"]=t[k]/t.dynamic*100
    t["weighted_sign_fraction"]=t.oracle_keep_sign/t.oracle.replace(0,np.nan)
    t.to_csv(path/"strata.csv",index=False)


def main():
    device()
    hist=XOnlyCenter()
    helper=Support()
    native=Native()
    models,archive=restore(OUT/"42",42,600)
    d=dict(code=digest(Path(__file__)),training=digest(OUT/"42"/"fit_receipt.json"),
           offline_oracles_are_diagnostics=True,confirmation_opened=0,panels={})
    for name in ("activity","canonical"):
        if name=="activity":
            pool,index,s=load_activity("development")
        else:
            pool,index,s=load_registered(VALID,hist,helper)
            index["stratum"]="canonical"
        configure()
        features,r=prepare(pool,index,s,True,helper,native)
        x=compare(pool,index,features,models)
        assert len(x)==len(index)*len(models)*2
        p=RESULT/name
        p.mkdir(parents=True,exist_ok=True)
        x.to_csv(p/"windows.csv.gz",index=False)
        publish(x,p)
        d["panels"][name]=dict(windows=len(index),cache=r,rows=len(x))
    (RESULT/"receipt.json").write_text(json.dumps(d,indent=2)+"\n")
    print("Separated actual alignment from sign-constrained and amplitude-conditioned oracle room.",flush=True)


if __name__=="__main__":
    main()
