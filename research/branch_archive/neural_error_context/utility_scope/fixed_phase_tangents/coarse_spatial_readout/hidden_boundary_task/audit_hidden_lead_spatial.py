"""Independently reissue real held windows and audit first-frame spatial energy."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from boundary_data import HALF,load_fold
from decompose import product,table
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from issue_boundary import SCHEMES, prepare, read
from local_corrector import expand,pool
from stage_refinement_fields import filestamp


HERE=Path(__file__).resolve().parent
OUT=HERE/"audit"


def decomposition(y,delta):
    def sub(v):
        return F.avg_pool3d(v,(1,2,2)).repeat_interleave(2,dim=-2).repeat_interleave(2,dim=-1)
    def separate(v):
        coarse=expand(pool(v))
        mid=sub(v)
        return (coarse,mid-coarse,v-mid)
    a,b=separate(y),separate(delta)
    result={}
    for name,e,d in zip(("eight_cell","two_to_eight_cell","below_two_cell"),a,b):
        align=product(e,d)
        energy=product(d,d)
        result[name]=dict(energy=energy,alignment=align,utility=2*align-energy,base=product(e,e))
    torch.testing.assert_close(sum(m["utility"] for m in result.values()),2*product(y,delta)-product(delta,delta),
                               atol=2e-9,rtol=9e-6)
    return result


def run():
    setup()
    torch.set_num_threads(4)
    rows={key:[] for key in SCHEMES};scales=[];max_error=[]
    for j in (0,1,2):
        original,_=load_fold(j)
        f,y,_=original["held"]
        packet=dict(observed=f["x"],native=f["b"],history=f["h"],hidden=f["hidden"],
                    rate=torch.tensor([p["rate"] for p in f["rows"]]))
        auxiliary=HALF/str(j)/"auxiliary"/"outer"
        try:
            prepare({**packet,"future":y},auxiliary)
        except ValueError:
            pass
        else:
            raise AssertionError("Mis-specified issue accepted")
        legal=prepare(packet,auxiliary)
        for scheme,(_,modes,features) in SCHEMES.items():
            folder=HERE/f"{scheme}_fit"
            info=trusted(folder,"physical_leads.csv.gz")
            assert info["code"]==filestamp(HERE/f"run_{scheme}.py")
            q=features(legal)
            for arm in modes:
                r=read(folder/str(j)/arm/"step384.pt",q,scheme,arm)
                rows[scheme].append(table(f["rows"],dict(mse=product(y-r,y-r)),"held",j,arm,384,"complete"))
                if scheme=="resolution":
                    for key,value in decomposition(y-f["hidden"],r-f["hidden"]).items():
                        scales.append(table(f["rows"],value,"held",j,arm,384,key))
    counts={}
    keys=["file","origin","boundary","rate","lead","fold","arm"]
    for k,v in rows.items():
        a=pd.concat(v,ignore_index=True)
        expected=pd.read_csv(HERE/f"{k}_fit"/"physical_leads.csv.gz",low_memory=False)
        arms=SCHEMES[k][1]
        expected=expected.query('role=="held" and checkpoint==384 and arm in @arms')
        t=a.merge(expected,on=keys,validate="one_to_one")
        assert len(t)==len(a)==len(expected)==64*len(arms)*20
        np.testing.assert_allclose(t.mse_x,t.mse_y,atol=1e-9,rtol=6e-6)
        counts[k]=len(t)
        max_error.append(float((t.mse_x-t.mse_y).abs().max()))
    OUT.mkdir(exist_ok=True)
    trace=pd.concat(scales,ignore_index=True)
    trace.to_csv(OUT/"detail_energy.csv.gz",index=False,compression=GZIP)
    values=["base","energy","alignment","utility"]
    by=trace.groupby(["file","arm","lead","component"],as_index=False)[values].mean()
    by.groupby(["arm","lead","component"],as_index=False)[values].mean().to_csv(OUT/"detail_utility.csv",index=False)
    artifacts=0
    for entry in HERE.rglob("receipt.json"):
        if entry.parent==OUT:
            continue
        for key,digest in json.loads(entry.read_text()).get("products",{}).items():
            assert filestamp(entry.parent/key)==digest,(entry,key)
            artifacts+=1
    save(OUT,code=filestamp(__file__),standalone=filestamp(HERE/"issue_boundary.py"),replayed_leads=counts,
         products_verified=artifacts,maximum_mse_difference=max(max_error),new_native_denoises=0,new_confirmation_opened=0)
    print("Real reissuance and exact spatial projection",counts,"maximum difference",max(max_error),flush=True)


if __name__=="__main__":
    run()
