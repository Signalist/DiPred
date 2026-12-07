"""Separate direction and energy when a source-trained correction crosses media."""

import pandas as pd
import torch

from acquire_poitiers import sha_file
from fit_horizon_state import open_cache,save_receipt
from fit_joint_modalities import numeric
from fit_medium_transfer import OUT as FIT,ROOT,ROLES,load_fold,numerically_issued
from fit_private import load,predict
from initial_inputs import KEYS,fields,sources
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP

OUT=ROOT/"utility"
MODE="recurrent_seed"


def error_terms(r,d):
    axis=(1,2,3,4)
    reference=r.square().mean(axis)
    energy=d.square().mean(axis)
    dot=2*(r*d).mean(axis)
    corrected=(r-d).square().mean(axis)
    assert (corrected-reference+dot-energy).abs().max()<1e-8
    return torch.stack((reference,dot,energy,corrected),dim=1)


def components(y):
    avg=y.mean(dim=2,keepdim=True)
    return {"total":y,"mean":avg,"dynamic":y-avg}


@torch.inference_mode()
def run():
    p,groups,extra,proof=sources()
    bank=fields((*p.values(),extra))
    measured=(p,groups,extra,bank,open_cache())
    panels,a,b,c,data=numeric()
    numerical=(panels,a,b,c,numerically_issued())
    release=FIT/"42"
    note=read_json(release/"receipt.json")
    rows=[]
    for f,g in enumerate(FOLDS):
        _,_,targets=load_fold(f,g,measured,numerical)
        predictors={}
        for role in ROLES:
            key=f"{role}/{f}/{MODE}"
            path=release/key
            assert sha_file(path/"receipt.json")==note["fits"][key]
            predictors[role]=load(path,960)
        for target in targets:
            cues=target.features()
            r=(target.data["y"]-target.base()).cpu()
            output={role:predict(head,cues,MODE)[0] for role,head in predictors.items()}
            assert all(not d[:,:,0].any() for d in output.values())
            home="measured" if target.scope=="measured_original" else "numerical"
            part=target.data["rows"][KEYS].to_dict("records")
            for region,ix in (("complete",slice(None)),("early_without_first",slice(1,5)),
                              ("middle",slice(5,15)),("last5",slice(15,None))):
                base=components(r[:,:,ix])
                best=components(output[home][:,:,ix])
                for role,d in output.items():
                    for tag,x in components(d[:,:,ix]).items():
                        radius=x.square().mean((1,2,3,4),keepdim=True).sqrt()
                        goal=best[tag].square().mean((1,2,3,4),keepdim=True).sqrt()
                        balanced=x*(goal/radius.clamp_min(1e-8))
                        original=error_terms(base[tag],x)
                        changed=error_terms(base[tag],balanced)
                        rowdata=torch.cat((original,changed[:,1:]),dim=1).tolist()
                        rows.extend(dict(scope=target.scope,fold=f,region=region,component=tag,
                                         role=role,home=home,**i,reference_mse=a,twice_alignment=b,energy=c,
                                         candidate_mse=d,equal_energy_alignment=e,equal_energy=f0,
                                         equal_energy_mse=g0)
                                    for i,(a,b,c,d,e,f0,g0) in zip(part,rowdata))
    OUT.mkdir(exist_ok=True)
    v=pd.DataFrame(rows)
    v.to_csv(OUT/"per_window.csv.gz",index=False,compression=GZIP)
    keys=["scope","role","home","region","component","rate"]
    measures=["reference_mse","twice_alignment","energy","candidate_mse",
              "equal_energy_alignment","equal_energy","equal_energy_mse"]
    q=v.groupby(keys+["file"])[measures].mean().groupby(level=keys).mean().reset_index()
    q["effect_pct"]=100*(1-q.candidate_mse/q.reference_mse)
    q["equal_energy_effect_pct"]=100*(1-q.equal_energy_mse/q.reference_mse)
    q.to_csv(OUT/"summary.csv",index=False)
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),data=dict(measured=proof,numerical=data),
                 fits=sha_file(release/"receipt.json"),weighting_is_diagnostic_only=True,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
