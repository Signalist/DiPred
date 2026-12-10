"""Measure attainable lead and local complementarity on the fixed two-field reference."""

from pathlib import Path

import pandas as pd
import torch
from torch.nn.functional import avg_pool3d

from differential_data import Support
from fit_dynamic import setup
from fit_phase import GZIP, save
from innovation_assay import long_rows, measures
from score_innovation_assay import files
from stage_refinement_fields import filestamp

from reference_data import current, measured, numerical_anchors, unchecked_numeric


HERE=Path(__file__).resolve().parent
OUT=HERE/"headroom"


def expand(a,block):
    return a.repeat_interleave(block,dim=-2).repeat_interleave(block,dim=-1)


def range_score(e,z,limit):
    sign=2*(e*z).mean((1,3,4))-z.square().mean((1,3,4))
    return sign.clamp_min(-limit)


@torch.no_grad()
def inspect(p,name):
    """Compute nested oracle projections. All truth arguments stay in this assessment."""
    h,a,y=p.history,p.anchor,p.target
    d=a-h
    e=y-h
    align=(e*d).mean(1,keepdim=True)
    power=d.square().mean(1,keepdim=True)
    coefficient=lambda n,v: (n/v.clamp_min(1e-16)).clamp(0,1)
    global_=coefficient(align.mean((2,3,4),keepdim=True),power.mean((2,3,4),keepdim=True))
    temporal=coefficient(align.mean((3,4),keepdim=True),power.mean((3,4),keepdim=True))
    local=coefficient(avg_pool3d(align,(1,8,8)),avg_pool3d(power,(1,8,8)))
    draft={"native_anchor":a,"history_anchor":h,"equal_pair":h+.5*d,"oracle_window":h+global_*d,
           "oracle_lead":h+temporal*d,"oracle_local":h+expand(local,8)*d,**p.references}
    assert draft["oracle_local"].shape==h.shape
    checks=torch.stack([(draft[k]-y).square().mean((1,2,3,4)) for k in
                        ("oracle_local","oracle_lead","oracle_window","native_anchor")])
    assert (checks[:-1]<=checks[1:]+1e-8).all()
    table=p.meta
    result=[]
    for k,v in draft.items():
        result.append(long_rows(table,42,name,k,measures(y,v,torch.ones_like(y[:,:1]),a,v-a)))
    windows=table.assign(scope=name,alignment=(e*d).mean((1,2,3,4)).numpy(),energy=d.square().mean((1,2,3,4)).numpy(),
                         window_weight=global_.flatten().numpy(),local_native_share=local.mean((1,2,3,4)).numpy(),
                         lead_native_share=temporal.mean((1,2,3,4)).numpy())
    windows["native_utility"]=2*windows.alignment-windows.energy
    windows["first_native_utility"]=range_score(e,d,1e5)[:,0].numpy()
    return pd.concat(result,ignore_index=True),windows


def run():
    setup()
    torch.set_num_threads(4)
    helper=Support()
    mm=measured()
    panels=dict(old_numeric=numerical_anchors(unchecked_numeric("source_held"),False),
                current_numeric=current(helper),measured_original=mm["measured_original"],
                measured_expanded=mm["measured_expanded"])
    leads=[]; windows=[]
    for name,packet in panels.items():
        a,w=inspect(packet,name)
        leads.append(a)
        windows.append(w)
    final=pd.concat(leads,ignore_index=True)
    scan=pd.concat(windows,ignore_index=True)
    OUT.mkdir(exist_ok=True)
    final.to_csv(OUT/"leads.csv.gz",index=False,compression=GZIP)
    scan.to_csv(OUT/"windows.csv",index=False)
    risk=files(final,["scope","arm"],["mse"]).groupby(level=["scope","arm"]).mean().reset_index()
    table=risk.pivot(index="scope",columns="arm",values="mse")
    table.to_csv(OUT/"absolute_mse.csv")
    save(OUT,roles={k:dict(windows=len(v.obs),files=v.meta.file.nunique(),identity=v.identity)
                   for k,v in panels.items()},code=filestamp(__file__),data_code=filestamp(HERE/"reference_data.py"),
         new_native_denoises=0,new_confirmation_opened=0,optimizer_updates=0)
    print(table[["history_anchor","native_anchor","equal_pair","oracle_window","oracle_lead","oracle_local"]]
          .round(7).to_string(),flush=True)


if __name__=="__main__":
    run()
