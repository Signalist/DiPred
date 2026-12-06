"""Explain how the actual neural velocity increment uses its explicit support path."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired
from issue_lookup import LookupIssue
from kinematics_data import digest
from learned_lookup import HERE, batch, center, format_data, slices
from local_data import load_pool
from physical_metrics import rows as physical_rows
from readout_data import VALID
from space_time import restore
from projected_phase import select


PATH = HERE/"paths"
KEYS = ["role","domain","file","rate","stratum","arm"]


@torch.inference_mode()
def score(run,data,index):
    prepared = format_data(data,index,run.support)
    raw,terms = [],[]
    gain = []
    hnd = run.net.direct.register_forward_hook(lambda _module,_inputs,result:gain.append(result))
    try:
        for s in slices(len(index),batch=20):
            f,b,h,y = batch(prepared,s,"learned")
            predicted,_,p = run.net(f)
            a = .75*gain.pop().tanh()[...,-1,None]*(p.double()@f["errors"])
            options = dict(full=predicted, removed=predicted-a, transported=a,
                           fixed=torch.zeros_like(predicted))
            correction = {k:center(restore(value.reshape(len(h),4,4,20,4).double()@b.double()))
                          for k,value in options.items()}
            assert (correction["removed"]+correction["transported"]-correction["full"]).abs().max()<1e-6
            tags = index.iloc[s].to_dict("records")
            for k,step in correction.items():
                raw.extend(physical_rows(tags,k,h+step,y,h))
                norm = step.square().flatten(1).mean(1)
                dot = (step*center(y-h)).flatten(1).mean(1)
                terms.extend(dict(t,arm=k,energy=a,dot=b)
                             for t,(a,b) in zip(tags,torch.stack((norm,dot),dim=-1).tolist()))
    finally:
        hnd.remove()
    return pd.DataFrame(raw),pd.DataFrame(terms)


def summary(raw,path):
    measures = ["mse","dynamic","lag1","lag4","mean_field"]
    f = raw.groupby(KEYS)[measures].mean().reset_index()
    f.to_csv(path/"file.csv",index=False)
    out = []
    for (d,s),group in f.groupby(["domain","stratum"]):
        for a,b in (("full","removed"),("transported","fixed"),("removed","fixed"),("full","fixed")):
            for metric in measures:
                p=paired(group[group.arm.isin((a,b))],metric,"arm",a,b)
                out.append(dict(domain=d,stratum=s,arm=a,reference=b,metric=metric,**p))
    pd.DataFrame(out).to_csv(path/"paired.csv",index=False)


def main():
    run = LookupIssue("learned")
    log = dict(code=digest(Path(__file__)),native_calls=0,confirmation_opened=0,panels={})
    for panel in ("activity","canonical"):
        if panel=="activity":
            data,index,_ = select("development")
        else:
            data,index,_ = load_pool(VALID)
            index["stratum"] = "canonical"
        f,d = score(run,data,index)
        assert len(f)==80*len(index) and len(d)==4*len(index)
        assert np.isfinite(d[["energy","dot"]]).all().all()
        target = PATH/panel
        target.mkdir(parents=True,exist_ok=True)
        f.to_csv(target/"physical_leads.csv.gz",index=False)
        d.to_csv(target/"alignment.csv.gz",index=False)
        summary(f,target)
        log["panels"][panel]=dict(windows=len(index),records=len(f))
    (PATH/"receipt.json").write_text(json.dumps(log,indent=2)+"\n")
    print("Scored the isolated explicit support path in all real held windows.",flush=True)


if __name__=="__main__":
    main()
