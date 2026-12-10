"""Earlier observed shifts applied to two predictors of the identical first four targets."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from calibration_data import held_archive, held_fold
from differential_data import Support
from fit_dynamic import setup
from fit_mixed_piv import base_meta
from fit_phase import GZIP, save, trusted
from phase_basis import limit, reconstruct, rms
from phase_state import tangents
from piv_bridge import SPLITS, common, loaded_bridge
from refinement_net import build
from ridge_field_refinement import forecast
from run_phase import SEEDS, locked
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp, trusted_bank
from train_phase_state import packet
from transfer_bridge import OUT as BRIDGE, rows_for

HERE=Path(__file__).resolve().parent
OUT=HERE/"same_horizon"


def points(x,p,helper,note,scale):
    a,_=helper.forecasts(x)
    g=tangents(a-x.mean(2,keepdim=True))/scale
    a=a/scale
    b=p["base"][:,:,:4]
    out={}
    for mode,key in (("signed","signed_state"),("shifted","shifted_state")):
        s=4*p["observed"][key][:,:2,:8].mean(1)
        beta=note["scalars"]["short/"+mode]
        d=(g*(s*beta)[:,:,None,None,None,None]).sum(1)
        coord=(p["jac"][:,:4]@(s*beta)[:,None,:,None]).squeeze(-1)
        coord=limit(coord,p["cap"][:,:4])*p["scale"]
        e=reconstruct(p["q"][:,:4],coord,b)
        rho=torch.minimum(rms(d),rms(e))
        u=d*(rho/rms(d).clamp_min(1e-14))[:,None,:,None,None]
        z=e*(rho/rms(e).clamp_min(1e-14))[:,None,:,None,None]
        torch.testing.assert_close(rms(u),rms(z),rtol=9e-6,atol=3e-9)
        out[mode]={"aux":(a.cpu(),u.cpu()),"issued":(b.cpu(),z.cpu())}
    return out


def records(m,seed,scope,fields,target,mask=None):
    vis=torch.ones_like(target[:,:1]) if mask is None else mask[:,None].to(target)
    z=[]
    for arm,v in fields.items():
        for method,(b,d) in v.items():
            z.append(rows_for(m,seed,scope,method,arm,target-b,d,d,vis))
    return pd.concat(z,ignore_index=True)


@torch.inference_mode()
def issue():
    from dataset_v5 import LOCAL

    setup()
    torch.set_num_threads(4)
    helper=Support()
    archive=held_archive()
    old,meta=trusted_bank("poitiers_inputs")
    orig,frozen=trusted_bank("poitiers_predictions")
    assert old["rows"]==orig["rows"] and not frozen["read_future"]
    rates=np.full(len(old["rows"]),2)
    raw=common(pd.DataFrame(dict(rate=rates)),old["raw"])
    scale=meta["scale"]
    bank={}
    for s in SEEDS:
        for j in range(4):
            x,out,q,f,ref=held_fold(j,s,archive)
            metadata,*_=loaded_bridge(j)
            ids=np.flatnonzero(metadata.panel.eq(x)&metadata.group.isin(SPLITS[j]))
            assert base_meta(metadata.iloc[ids]).input_sha256.tolist()==out.input_sha256.tolist()
            obs=archive[2]["x"][ids].cuda()
            w,factors,scalar,ident=locked(s,j)
            p=packet(q,obs,ref["native"].cuda(),forecast(q,w)-q.mean,factors,scalar,helper)
            note=trusted(BRIDGE/str(s)/str(j),"paired_leads.csv.gz")
            moves=points(obs,p,helper,note,1.)
            loc=OUT/str(s)/str(j)
            loc.mkdir(exist_ok=True,parents=True)
            m=out[["file","group","origin","rate","input_sha256"]]
            records(m,s,x,moves,f[:,:,:4].cpu()).to_csv(loc/"leads.csv.gz",index=False,compression=GZIP)
            save(loc,scope=x,seed=s,fold=j,code=filestamp(__file__),
                 bridge=filestamp(BRIDGE/str(s)/str(j)/"receipt.json"),prior=ident,
                 new_native_denoises=0,new_confirmation_opened=0)
            if j==3:
                k=str(s)
                q=build(raw["x"],raw["signed"],rates,raw["native"],old["specialist"][k]*scale,old["additive"][k]*scale)
                prior=orig["fields"][f"{s}/matched_ridge"].cuda()*scale-q.mean
                o=packet(q,raw["x"].cuda(),raw["native"].cuda(),prior,factors,scalar,helper,units=scale)
                bank[k]=points(raw["x"].cuda(),o,helper,note,scale)
    place=OUT/"poitiers"
    place.mkdir(exist_ok=True,parents=True)
    file=LOCAL/"fixed_blend_residual"/"same_horizon_displacement_poitiers.pt"
    tmp=file.with_suffix(".part")
    torch.save(bank,tmp)
    tmp.replace(file)
    save(place,bank=file.name,bank_sha=filestamp(file),labels_used=False,code=filestamp(__file__),
         native_calls=0,new_native_denoises=0,new_confirmation_opened=0)


def score():
    from dataset_v5 import LOCAL
    from poitiers_refinement import old_data

    torch.set_num_threads(4)
    place=OUT/"poitiers"
    lock=json.loads((place/"receipt.json").read_text())
    assert not lock["labels_used"]
    loc=LOCAL/"fixed_blend_residual"/lock["bank"]
    assert filestamp(loc)==lock["bank_sha"]
    frozen=torch.load(loc,map_location="cpu",weights_only=True)
    old,y_sha,truth=old_data(True)
    m=pd.DataFrame(old["rows"])[["file","group","origin"]].assign(rate=2)
    old_data_=[records(m,int(s),"poitiers",v,truth["y"][:,:,:4],truth["mask"][:,:4]) for s,v in frozen.items()]
    here=place/"score"
    here.mkdir(exist_ok=True)
    pd.concat(old_data_,ignore_index=True).to_csv(here/"leads.csv.gz",index=False,compression=GZIP)
    save(here,truth=y_sha,issue=filestamp(place/"receipt.json"),new_native_denoises=0,new_confirmation_opened=0)
    output=[]
    parts=[]
    for s in SEEDS:
        for j in range(4):
            base=OUT/str(s)/str(j)
            trusted(base,"leads.csv.gz")
            parts.append(pd.read_csv(base/"leads.csv.gz"))
    x=pd.concat((*parts,*old_data_),ignore_index=True)
    for (scope,mode,task),p in x.groupby(["scope","variant","task"]):
        table=p.groupby(["group","file","seed"])[["calibrated","reference"]].mean().groupby(["group","file"]).mean()
        output.append(dict(scope=scope,variant=mode,predictor=task,**boot(table,gain)))
    z=pd.DataFrame(output)
    z.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=filestamp(__file__),new_native_denoises=0,new_confirmation_opened=0)
    print(z.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage",choices=("issue","score"))
    (issue if a.parse_args().stage=="issue" else score)()
