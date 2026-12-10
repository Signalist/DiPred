"""Compare fixed timing profiles on common real future indices."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from score_innovation_assay import files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp

import strong_measured
from reference_data import measured
from support_utility import LOCAL, HERE, PREVIOUS, TAG, known_predictions, past_fields, truths


OUT=HERE/"clock_stress"
PROGRESS=.036/.04
LEADS=torch.arange(2,18,dtype=torch.float64)
CLOCKS=("identity","clock_ratio","inverse_clock","matched_blur","inverse_blur","offset_minus2",
        "offset_minus1","offset_plus1","offset_plus2")
OFFSETS=("identity","offset_minus2","offset_minus1","offset_plus1","offset_plus2")


def sample(x,p):
    assert float(p.min())>=0 and float(p.max())<=19
    j=p.floor().long()
    next_=(j+1).clamp_max(19)
    a=(p-j).to(x.dtype)[None,None,:,None,None]
    return x[:,:,j]*(1-a)+x[:,:,next_]*a


def clock(x,k):
    seq=LEADS+1
    if k=="identity":
        return x[:,:,LEADS.long()]
    if k.startswith("offset_"):
        shift={"offset_minus2":-2,"offset_minus1":-1,"offset_plus1":1,"offset_plus2":2}[k]
        return sample(x,LEADS+shift)
    matched=k in ("clock_ratio","matched_blur")
    target=seq*(PROGRESS if matched else 1/PROGRESS)-1
    if k.endswith("blur"):
        a=(target-target.floor())
        mass=(a*(1-a)).to(x.dtype)[None,None,:,None,None]
        l=LEADS.long()
        return (1-mass)*x[:,:,l]+.5*mass*(x[:,:,l-1]+x[:,:,l+1])
    return sample(x,target)


def measures(p,y,mask):
    e=y-p
    exact=(e.square().mean(1)*mask).sum((2,3))/mask.sum((2,3))
    consistent=mask.all(1)
    support=consistent[:,None,None]
    u=e-e.mean(2,keepdim=True)
    d=(u.square()*support).sum((1,2,3,4))/(2*e.shape[2]*consistent.sum((1,2)))
    return exact,d


def records(p,y,valid,meta,site,arm):
    ids=LEADS.long()
    h=pd.concat([meta.assign(lead=int(j)+1) for j in ids],ignore_index=True)
    rows=[]
    pace={}
    for k in CLOCKS:
        predicted=clock(p,k)
        r,d=measures(predicted,y[:,:,ids],valid[:,ids])
        rows.append(h.assign(site=site,arm=arm,clock=k,seed=42,mse=r.T.reshape(-1).numpy(),
                             dynamic=d.repeat(len(ids)).numpy()))
        pace[k]=r.numpy()
    assert np.isfinite(pace["identity"]).all()
    return pd.concat(rows,ignore_index=True)


def source_data():
    panels=measured()
    p=strong_measured.OOF
    safety=trusted(p,"nested_groups.csv")
    store=Path(os.environ.get("DIPRED_CONTROLLED_TRANSFER_CACHE","/tmp/dipred-controlled-transfer-v1"))
    file=store/safety["pack"]
    assert filestamp(file)==safety["pack_sha256"] and safety["no_stored_future_targets"]
    docs=torch.load(file,map_location="cpu",weights_only=True)
    rows=[]
    for stage in docs["folds"]:
        site=stage["scope"]
        q=strong_measured.packet(stage["outer"],stage["outer_issue"],panels[site])
        y=q.target
        m=q.meta[["file","origin","rate","group"]]
        truthmask=torch.ones_like(y[:,0],dtype=torch.bool)
        v={"frozen_direct":q.anchor,"history":q.history,"native":q.native,"ordinary_ridge":q.references["ordinary_ridge"]}
        for k,prediction in v.items():
            rows.append(records(prediction,y,truthmask,m,site,k))
    return rows,safety["pack_sha256"]


def run():
    setup()
    torch.set_num_threads(4)
    raw,a,_,_,reference=past_fields()
    new,issued=known_predictions()
    observed,truth=truths()
    y,valid=observed["y"],observed["mask"]
    full={"frozen_direct":a["anchor"]/a["velocity_ratio"],"native":raw["shared"]["native"],
          "ordinary_ridge":raw["shared"]["ordinary_ridge"],
          **{k:torch.stack([new[j,k] for j in (42,7,109)]).mean(0) for k in ("direct_raw","direct_signed")}}
    meta=pd.DataFrame(raw["rows"])[["file","origin","rate","group"]]
    rows=[records(p,y,valid,meta,"poitiers",k) for k,p in full.items()]
    sources,anchor=source_data()
    data=pd.concat((*rows,*sources),ignore_index=True)
    assert not data.duplicated(["site","file","origin","rate","clock","arm","lead"]).any()
    stats=[]
    oracles=[]
    for (site,arm),q in data.groupby(["site","arm"]):
        for label,z in (("full",q),*((f"rate{k}",r) for k,r in q.groupby("rate"))):
            t=files(z,["clock"],["mse","dynamic"])
            for metric in ("mse","dynamic"):
                c=t[metric].unstack("clock")
                for v in CLOCKS:
                    if v!="identity":
                        stats.append(dict(site=site,arm=arm,scope=label,metric=metric,method=v,
                                          comparison="identity",**boot(c[[v,"identity"]],gain)))
                for a,b in (("clock_ratio","matched_blur"),("inverse_clock","inverse_blur")):
                    stats.append(dict(site=site,arm=arm,scope=label,metric=metric,method=a,comparison=b,
                                      **boot(c[[a,b]],gain)))
                i=c[list(OFFSETS)].idxmin(axis=1)
                v=c[list(OFFSETS)].min(axis=1)
                for (group,file),mode in i.items():
                    oracles.append(dict(site=site,arm=arm,scope=label,metric=metric,file=file,group=group,
                                        offline_profile=mode,oracle_risk=float(v.loc[(group,file)]),
                                        original_risk=float(c.loc[(group,file),"identity"])))
    OUT.mkdir(exist_ok=True)
    data.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    table=pd.DataFrame(stats)
    table.to_csv(OUT/"paired.csv",index=False)
    pd.DataFrame(oracles).to_csv(OUT/"offline_file_offsets.csv",index=False)
    save(OUT,code=filestamp(__file__),protocol=filestamp(HERE/"CLOCK_PROTOCOL.md"),old_reference=reference["sha256"],
         old_issued=issued["issued"],verified_target=truth,measured_frozen=anchor,common_leads=[3,18],ratio=PROGRESS,
         optimizer_updates=0,new_native_denoises=0,new_confirmation_opened=0)
    select=table.query('scope=="full" and metric=="mse" and arm=="frozen_direct"')
    print(select[["site","method","comparison","effect_pct","reynolds_lo","reynolds_hi"]].round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
