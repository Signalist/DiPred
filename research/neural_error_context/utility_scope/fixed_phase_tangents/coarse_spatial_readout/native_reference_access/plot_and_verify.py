"""Audit shared lead rows and plot actual risks for both numerical screens."""

import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch

from differential_data import Support
from field_data import development
from fit_dynamic import setup
from fit_phase import save, trusted
from innovation_assay import measures
from innovation_packets import numeric_inputs
from score_innovation_assay import files
from stage_refinement_fields import filestamp


HERE=Path(__file__).resolve().parent
CREDIT=HERE.parent/"first_lead_credit"/"results"
ACCESS=HERE/"results"
ARMS={"native":("Native","#777777"),"simple_refit":("SimpleRes","#9e68aa"),
      "frozen_spatial":("Frozen spatial","#282828"),"mixed_w16":("Mixed recurrent","#0075a7"),
      "first_weighted":("First-lead training weight","#bd741c"),"parallel":("Matched parallel","#378e70"),
      "frozen_history":("Frozen history","#5e5180"),"strict_history":("History-only refit","#bd741c"),
      "inherited_native":("Native in anchor only","#378e70")}
spec=spec_from_file_location("mixed_readout_issue",HERE/"issue.py")
assert spec is not None and spec.loader is not None
entry=module_from_spec(spec)
spec.loader.exec_module(entry)


def verified_products(root):
    total=0
    for path in root.rglob("receipt.json"):
        data=json.loads(path.read_text())
        for name,sha in data.get("products",{}).items():
            assert hashlib.sha256((path.parent/name).read_bytes()).hexdigest()==sha
            total+=1
    return total


def figures(raw,output,keys):
    q=raw[raw.arm.isin(keys)&raw.checkpoint.eq(384)].copy()
    id_=["file","rate","lead","seed","arm","origin","boundary"]
    assert not q.duplicated(id_).any()
    assert q.groupby(["rate","arm","file","seed","origin","boundary"]).lead.nunique().eq(20).all()
    dims=["rate","lead","arm"]
    by=files(q,dims,("mse",)).groupby(level=dims).mean().reset_index()
    natives=by[by.arm.eq("native")][["rate","lead","mse"]].rename(columns={"mse":"native_mse"})
    by=by.merge(natives,on=["rate","lead"],validate="many_to_one")
    by["gain"]=100*(1-by.mse/by.native_mse)
    output.mkdir(exist_ok=True)
    by.to_csv(output/"curves.csv",index=False)
    for rate,part in by.groupby("rate"):
        for metric,ylabel in (("mse","Physical velocity MSE"),("gain","MSE reduction vs Native (%)")):
            fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
            for arm in keys:
                p=part[part.arm.eq(arm)].sort_values("lead")
                assert p.lead.tolist()==list(range(1,21))
                name,color=ARMS[arm]
                ax.plot(p.lead,p[metric],label=name,color=color,marker="o",ms=2,lw=1.45)
            if metric=="mse":
                ax.set_yscale("log")
            else:
                ax.axhline(0,color="#999999",lw=.7)
            ax.set(xlabel="Forecast frame",ylabel=ylabel,xlim=(.8,20.2),xticks=[1,5,10,15,20])
            ax.legend(ncol=2,frameon=False,fontsize=8)
            ax.grid(alpha=.2,axis="y")
            path=output/f"rate{rate}_{metric}.png"
            fig.savefig(path,dpi=150)
            plt.close(fig)
            with Image.open(path) as im:
                assert im.size==(1500,600)
    save(output,physical_leads=20,images=4,new_confirmation_opened=0,new_native_denoises=0)


@torch.no_grad()
def verify_issuance(access,credit):
    setup()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    bank=dict(development(Support()))["strong"]
    source,meta,_=numeric_inputs()
    assert bank["meta"][["file","group","rate","origin","boundary"]].equals(meta[["file","group","rate","origin","boundary"]])
    observed=source["x"]
    native=bank["references"]["native"]
    history=bank["references"]["frozen_history_spatial"]
    ref=bank["references"]["frozen_spatial"]
    scores={}
    for arm,df in (("strict_history",access),("inherited_native",access),
                   ("first_weighted",credit),("parallel",credit)):
        diff=0.
        for g,rows in bank["meta"].groupby("group"):
            ix=rows.index.to_numpy()
            fields=dict(observed=observed[ix],history=history[ix],rate=rows.rate.to_numpy())
            if arm!="strict_history":
                fields["reference"]=ref[ix]
            if arm in ("first_weighted","parallel"):
                fields["native"]=native[ix]
                folder=CREDIT/arm/str(int(g))/"model"
            else:
                folder=ACCESS/str(int(g))/arm
            trusted(folder,"step384.pt")
            result=entry.issue(folder/"step384.pt",arm,fields).cpu()
            y=bank["truth"][ix].cpu()
            base=ref[ix]
            values=measures(y,result,torch.ones_like(y[:,:1]),base,result-base)["mse"].numpy()
            old=df[df.arm.eq(arm)&df.seed.eq(42)&df.checkpoint.eq(384)&df.group.eq(g)]
            for j,(_,m) in enumerate(rows.iterrows()):
                v=old[(old.file.eq(m.file))&old.rate.eq(m.rate)&old.origin.eq(m.origin)&old.boundary.eq(m.boundary)].sort_values("lead")
                assert len(v)==20
                np.testing.assert_allclose(values[j],v.mse,rtol=7e-6,atol=1e-9)
                diff=max(diff,float(np.max(np.abs(values[j]-v.mse.to_numpy()))))
        scores[arm]=diff
    return scores


def run():
    dirs=[CREDIT/name/"replication" for name in ("first_weighted","parallel")]
    for d in [*dirs,ACCESS]:
        trusted(d,"leads.csv.gz")
    learned=[pd.read_csv(d/"leads.csv.gz") for d in dirs]
    access=pd.read_csv(ACCESS/"leads.csv.gz")
    same=learned[0][learned[0].arm.isin(("mixed_w16","frozen_spatial"))]
    other=learned[1][learned[1].arm.isin(("mixed_w16","frozen_spatial"))]
    keys=["file","rate","lead","seed","arm","origin","boundary","checkpoint"]
    p=same.merge(other,on=keys,validate="one_to_one")
    assert len(p)==len(same)==len(other)
    np.testing.assert_allclose(p.mse_x,p.mse_y,rtol=2e-7,atol=1e-10)
    stable=access[access.arm.isin(("native","simple_refit"))]
    credit=pd.concat((same,stable,learned[0][learned[0].arm.eq("first_weighted")],learned[1][learned[1].arm.eq("parallel")]),
                     ignore_index=True)
    figures(credit,CREDIT/"figures",("native","simple_refit","frozen_spatial","mixed_w16","first_weighted","parallel"))
    figures(access,ACCESS/"figures",("native","simple_refit","frozen_spatial","frozen_history","mixed_w16",
                                     "inherited_native","strict_history"))
    out=dict(native_verified_products=verified_products(ACCESS),credit_verified_products=verified_products(CREDIT),
             standalone_mse_max_difference=verify_issuance(access,credit),physical_leads=20,
             new_confirmation_opened=0,new_native_denoises=0,code=filestamp(__file__),issue_code=filestamp(entry.__file__))
    path=HERE/"verification.json"
    path.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
    print(json.dumps(out,indent=2,sort_keys=True),flush=True)


if __name__=="__main__":
    run()
