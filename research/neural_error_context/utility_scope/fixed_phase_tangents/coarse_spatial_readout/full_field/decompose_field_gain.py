"""Diagnose whether the fitted field gain follows the existing spatial correction."""

import numpy as np
import pandas as pd
import torch

from differential_data import Support
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from innovation_assay import long_rows, measures
from score_innovation_assay import files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp

from field_data import development
from spatial_model import SpatialCorrector
from train_full_field import OUT, SEEDS, STEPS, readout


def project(d,a):
    r=d.double()
    x=a.double()
    dims=(1,3,4)
    alpha=(r*x).mean(dims,keepdim=True)/x.square().mean(dims,keepdim=True).clamp_min(1e-20)
    v=x*alpha
    rest=r-v
    assert (v*rest).mean(dims).abs().max()<1e-10
    return v.float(),rest.float()


@torch.no_grad()
def run():
    setup()
    torch.set_num_threads(4)
    arc,pack=next(development(Support()))
    assert arc=="strong"
    old=pack["references"]["frozen"]
    base=pack["center"].cpu()
    y=pack["truth"].cpu()
    m=pack["meta"][["file","group","rate","origin","boundary"]]
    mask=torch.ones_like(y[:,:1])
    net=SpatialCorrector().cuda()
    result=[]
    for seed in SEEDS:
        path=OUT/"fits"/str(seed)/"empty_recurrent"
        step=str(STEPS[-1])
        trusted(path,f"step{step}.pt")
        w=torch.load(path/f"step{step}.pt",map_location="cpu",weights_only=True)
        net.load_state_dict(w)
        vectors=[]
        for start in range(0,len(m),8):
            _,d,_=readout(net,pack,"empty_recurrent",slice(start,start+8))
            vectors.append(d.cpu())
        action=torch.cat(vectors)
        parallel,orth=project(action,base-old)
        torch.testing.assert_close(action,parallel+orth,atol=2e-8,rtol=5e-6)
        for arm,d in (("full_update",action),("parallel",parallel),("orthogonal",orth),
                      ("frozen_spatial",torch.zeros_like(action))):
            result.append(long_rows(m,seed,"numeric_strong",arm,measures(y,base+d,mask,base,d)))
    raw=pd.concat(result,ignore_index=True)
    audit=OUT/"spatial_direction_audit"
    audit.mkdir(exist_ok=True)
    raw.to_csv(audit/"leads.csv.gz",index=False,compression=GZIP)
    group=files(raw,["arm"],("mse","base","energy","alignment","utility"))
    avg=group.groupby(level="arm").mean()
    avg.to_csv(audit/"physics.csv")
    wide=group.mse.unstack("arm")
    result=pd.DataFrame([dict(arm=k,reference="frozen_spatial",**boot(wide[[k,"frozen_spatial"]],gain))
                         for k in ("full_update","parallel","orthogonal")])
    result.to_csv(audit/"paired.csv",index=False)
    save(audit,code=filestamp(__file__),diagnostic_projection_only=True,
         new_native_denoises=0,new_confirmation_opened=0)
    print(result.round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
