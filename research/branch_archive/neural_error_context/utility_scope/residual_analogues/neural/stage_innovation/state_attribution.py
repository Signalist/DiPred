"""Distinguish direction, amplitude, and unique head innovations after training."""

import json

import pandas as pd
import torch

from analyze_alignment import paired
from archive_stage import matching_bank
from band_basis import dot, norm, tile, unit, untile
from episode_data import Support
from fit_material import set_device
from fit_stage_state import HERE, OUT as STATE, STEPS, predict, restore
from kinematics_data import digest
from measured_overlap import IDENT
from physical_metrics import rows
from projected_phase import short_issues
from stage_directions import BASE, group, ungroup
from stage_state import ARMS

OUT=HERE/"attribution"


def reconstruct(x,template):
    box=tile(template)
    return untile(ungroup(x,box),template)


def align(a,b):
    p,q=(x.flatten(1) for x in (a,b))
    return (p*q).sum(1)/(p.square().sum(1)*q.square().sum(1)).clamp_min(1e-24).sqrt()


@torch.inference_mode()
def main():
    set_device()
    OUT.mkdir(exist_ok=True)
    root=STATE/"42"
    trained=json.loads((root/"receipt.json").read_text())
    bank,index,_,binding=matching_bank()
    keep=index.role.eq("source_selection").to_numpy()
    data={k:v[keep] for k,v in bank.items()}
    idx=index.loc[keep,list(IDENT)].reset_index(drop=True)
    assert len(idx)==15
    assert set(idx.file)==set(k for k in index[index.role.eq("source_selection")].file)
    data["support"]=short_issues(data["x"],Support())
    c=.5*(data[BASE]+data["ordinary_logit"])
    target=data["y"]
    e=group(tile(target-c))
    direction={}
    for arm in ARMS:
        m=restore(root,arm,STEPS[-1],trained["weights"][arm])
        delta=predict(m,{k:v for k,v in data.items() if k!="y"},arm)
        direction[arm]=group(tile(delta))
    same=torch.stack([norm(s) for s in direction.values()]).amin(0)
    same_power_err=0.
    scores=rows(idx.to_dict("records"),"midpoint",c,target,c)
    accounting=[]
    for arm,v in direction.items():
        matching=unit(v)*same
        same_power_err=max(same_power_err,float((norm(matching)-same).abs().max()))
        amplitude=(dot(e,v)/dot(v,v).clamp_min(1e-16)).clamp(0,2)
        sign=torch.where(dot(e,matching)<0,-matching,matching)
        for mode,d in dict(actual=v,matched_energy=matching,oracle_amplitude=v*amplitude,oracle_sign=sign).items():
            name=f"{arm}_{mode}"
            correction=reconstruct(d,c)
            scores.extend(rows(idx.to_dict("records"),name,c+correction,target,c))
        all_scores=[align(v,e),align(v,direction["physical"]),align(v,direction["time_wrong"]),
                    align(v,direction["space_wrong"]),(v*e).flatten(1).mean(1),v.square().flatten(1).mean(1)]
        columns=["cosine_true","cosine_physical","cosine_time_wrong","cosine_space_wrong","inner","mse_adjust_energy"]
        accounting.append(pd.concat((idx,pd.DataFrame(torch.stack(all_scores,dim=1).cpu().numpy(),columns=columns)),axis=1).assign(arm=arm))
    assert same_power_err<2e-6
    raw=pd.DataFrame(scores)
    assert len(raw)==6300 and raw.groupby([*IDENT,"arm"]).lead.nunique().eq(20).all()
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False)
    pd.concat(accounting,ignore_index=True).to_csv(OUT/"direction_windows.csv",index=False)
    z=raw.assign(first=raw.mse.where(raw.lead.eq(1)),late5=raw.mse.where(raw.lead.ge(16)))
    tests=[]
    for arm in ("ordered","physical","time_wrong","space_wrong","parallel_ordered"):
        for mode in ("actual","matched_energy","oracle_amplitude","oracle_sign"):
            name=f"{arm}_{mode}"
            rivals=["midpoint"]
            if arm=="ordered":
                rivals += [f"{q}_{mode}" for q in ARMS if q!="ordered"]
            for ref in rivals:
                for metric in ("mse","dynamic","lag1","lag4","first","late5"):
                    out=paired(z[z.arm.isin((name,ref))],metric,"arm",name,ref)
                    tests.append(dict(arm=arm,mode=mode,reference=ref,metric=metric,**out))
    pd.DataFrame(tests).to_csv(OUT/"paired.csv",index=False)
    proof=dict(code=digest(HERE/"state_attribution.py"),learned=digest(root/"receipt.json"),bound_state_archive=binding,
               physical_leads=len(raw),max_matched_norm_error=same_power_err,held_windows=len(idx),
               native_calls=0,independent_confirmation_opened=0)
    (OUT/"receipt.json").write_text(json.dumps(proof,indent=2)+"\n")
    print("Verified direction and matched amplitudes for",len(idx),"real measured forecasts",flush=True)


if __name__=="__main__":
    main()
