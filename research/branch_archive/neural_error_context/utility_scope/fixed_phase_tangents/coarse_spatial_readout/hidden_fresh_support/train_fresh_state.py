"""Train the matched fresh-state corrections on strict group-held hidden references."""

import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from fresh_state import ARMS, CUTS, FreshResidual, lawful_features
from generator import draw, fit
from innovation_assay import long_rows, measures
from reference_data import Packet, ids_allowed
from score_innovation_assay import files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp
from train_coverage import gradient


HERE=Path(__file__).resolve().parent
NESTED=HERE/"nested_hidden"
OUT=HERE/"fresh_state_fit"
PREVIOUS=HERE.parent/"matched_generator_support"/"motion_replication"
CACHE=Path(os.environ.get("DIPRED_MATCHED_GENERATOR_CACHE","/tmp/dipred-matched-generator-support-v1"))
STEPS=(128,384)
SEED=42


def packet(data,y):
    return Packet(pd.DataFrame(data["rows"]),data["x"],y,data["b"],data["h"],data["hidden"],{},{})


def interval(meta):
    return .02*torch.as_tensor(meta.rate.to_numpy(),device="cuda",dtype=torch.float32)


@torch.no_grad()
def aux_forecast(net,past,dt):
    whole,short=[],[]
    for x,time in zip(past.split(12),dt.split(12)):
        whole.append(net(x,time,20).cpu())
        short.append(torch.stack([net(x[:,:,:k],time,4).cpu() for k in CUTS],1))
    return {"whole":torch.cat(whole),"short":torch.cat(short)}


def aux_fit(a,fit_ids,cuts,folder,seed):
    m=a.meta.iloc[fit_ids].reset_index(drop=True)
    obs=a.obs[fit_ids].cuda()
    look=draw(m,384,seed)
    net=fit("latest",obs,a.target[fit_ids].cuda(),interval(m),look,folder,seed,sorted(m.group.unique()))
    return aux_forecast(net,cuts.obs.cuda(),interval(cuts.meta))


def sub(a,idx):
    return Packet(a.meta.iloc[idx].reset_index(drop=True),a.obs[idx],a.target[idx],a.native[idx],a.history[idx],a.anchor[idx],{},{})


def cross_fit(a,b,note,folder):
    field={"whole":torch.zeros_like(a.obs),"short":torch.zeros((len(a.obs),3,2,4,32,64))}
    seen=np.zeros(len(a.obs),dtype=int)
    for k,row in enumerate(note["inner"]):
        issue=np.flatnonzero(a.meta.group.isin(row["held_groups"]).to_numpy())
        prompt=sub(a,issue)
        admissible,_=ids_allowed(a,prompt)
        assert len(admissible)==row["fit_windows"] and len(issue)==row["group_held_windows"]
        baseline=aux_fit(a,admissible,prompt,folder/f"inner{k}",SEED+k)
        for key in field:
            field[key][issue]=baseline[key]
        seen[issue]+=1
    assert (seen==1).all()
    held=aux_fit(a,np.arange(len(a.obs)),b,folder/"outer",SEED)
    return field,held


def pick(design, arm, idx):
    query,anchor,scale=design
    mode,carry=ARMS[arm]
    return dict(query=query[mode][idx],anchor=anchor[idx],scale=scale[idx],carry=carry)


@torch.no_grad()
def infer(model,data,arm):
    return torch.cat([model(**pick(data,arm,slice(j,j+12)))[0].cpu()
                      for j in range(0,len(data[1]),12)])


def train_model(a,b,target,arm,ledger,folder):
    torch.manual_seed(SEED)
    model=FreshResidual().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.002)
    scale=float((target-a[1]).square().mean())
    info=pick(a,arm,slice(0,4))
    p,h=model(**info)
    assert torch.equal(p,info["anchor"]) and h.var()>0
    del p,h
    logs=[];results={}
    start=perf_counter()
    for step,indices in enumerate(ledger,1):
        ix=torch.as_tensor(indices,device="cuda")
        q=pick(a,arm,ix)
        opt.zero_grad(set_to_none=True)
        issued,z=model(**q)
        risk=(issued-target[ix]).square().mean((1,3,4))
        loss=risk.mean()
        (loss/scale).backward()
        norms=tuple(gradient(m).item() for m in (model.encode,model.initial,model.update,model.decode))
        if step==2:
            assert min(norms)>0
        assert np.isfinite([loss.item(),*norms]).all()
        logs.append((step,loss.item(),risk[:,0].mean().item(),risk[:,:5].mean().item(),risk[:,-5:].mean().item(),
                     (issued-q["anchor"]).square().mean().item(),z.var().item(),*norms))
        opt.step()
        if step in STEPS:
            folder.mkdir(exist_ok=True,parents=True)
            torch.save(model.state_dict(),folder/f"step{step}.pt")
            results[step]=infer(model,b,arm)
    names=["step","mse","first","early5","late5","energy","state_variance","encoder_grad","initializer_grad",
           "update_grad","readout_grad"]
    pd.DataFrame(logs,columns=names).to_csv(folder/"train.csv",index=False)
    save(folder,seconds=perf_counter()-start,seed=SEED,updates=len(ledger),params=sum(p.numel() for p in model.parameters()))
    return results,infer(model,a,arm)


def score(p,points,role,step,fold):
    metadata=p.meta.assign(panel="measured_original")
    y=p.target
    valid=torch.ones_like(y[:,:1])
    values=[long_rows(metadata,SEED,"measured_original",arm,measures(y,v,valid,p.anchor,v-p.anchor))
            .assign(checkpoint=step,role=role,fold=fold) for arm,v in points.items()]
    return pd.concat(values,ignore_index=True)


def join_competitors(data):
    trusted(PREVIOUS,"leads.csv.gz")
    scored=pd.read_csv(PREVIOUS/"leads.csv.gz",low_memory=False)
    cn=["simple_refit","frozen_strong","ordinary_ridge","mixed_direct_motion","published_expanded_motion","full_motion"]
    fixed=scored.query('seed==42 and checkpoint==384 and scope=="measured_original" and arm in @cn')
    keys=["file","boundary","rate","lead"]
    rows=data.query('arm=="published_hidden" and role=="held" and checkpoint==384')[[*keys,"fold"]].copy()
    archive=fixed.drop(columns="fold",errors="ignore").merge(rows,on=keys,validate="many_to_one")
    assert len(archive)==len(rows)*len(cn) and not archive.duplicated([*keys,"arm"]).any()
    return pd.concat([data,*[archive.assign(role="held",checkpoint=k) for k in STEPS]],ignore_index=True)


def summary(data):
    test=data.query('role=="held"')
    q=test.assign(first=test.mse.where(test.lead.eq(1)),early5=test.mse.where(test.lead.le(5)),
                  late5=test.mse.where(test.lead.ge(16)))
    metrics=["mse","first","early5","late5","dynamic","mean_field","lag1","lag4"]
    results=[]
    for s,t in q.groupby("checkpoint"):
        p=files(t,["arm"],metrics)
        for metric in metrics:
            v=p[metric].unstack("arm")
            for arm in ARMS:
                for ref in ("published_hidden","parallel_raw","parallel_motion","parallel_stale","parallel_fresh",
                            "parallel_shifted","recurrent_fresh","recurrent_motion","frozen_strong","full_motion","native",
                            "simple_refit","ordinary_ridge","mixed_direct_motion","published_expanded_motion"):
                    if arm!=ref:
                        results.append(dict(checkpoint=s,metric=metric,arm=arm,reference=ref,**boot(v[[arm,ref]],gain)))
    return pd.DataFrame(results)


def run():
    setup()
    torch.set_num_threads(4)
    lock=trusted(NESTED,"registered.csv")
    assert lock["code"]==filestamp(HERE/"prepare_nested_hidden.py") and lock["protocol"]==filestamp(HERE/"PROTOCOL.md")
    complete=[]
    for j in pd.read_csv(NESTED/"registered.csv").fold:
        path=NESTED/str(j)/"receipt.json"
        proof=json.loads(path.read_text())
        pp,tt=(CACHE/proof[k] for k in ("predictors","label_archive"))
        assert filestamp(pp)==proof["predictors_sha256"] and filestamp(tt)==proof["label_sha256"]
        lawful=torch.load(pp,map_location="cpu",weights_only=True)
        targets=torch.load(tt,map_location="cpu",weights_only=True)
        a,b=(packet(lawful[k],targets[k]) for k in ("fitting","held"))
        same,details=ids_allowed(a,b)
        assert len(same)==len(a.obs)
        folder=OUT/str(j)
        old,issue=cross_fit(a,b,proof,folder/"auxiliary")
        projected=CACHE/f"hidden-age-auxiliary-{j}-{lock['issued'][:12]}.pt"
        torch.save({"fitting":old,"held":issue},projected)
        lag0,lag1=lawful_features(lawful["fitting"],old),lawful_features(lawful["held"],issue)
        ledger=draw(a.meta,STEPS[-1],SEED)
        guesses={k:train_model(lag0,lag1,a.target.cuda(),k,ledger,folder/k) for k in ARMS}
        report=[]
        for step in STEPS:
            p={k:z[step] for k,(z,_) in guesses.items()}
            report.append(score(b,{"published_hidden":b.anchor,"native":b.native,**p},"held",step,j))
        fitted={k:z for k,(_,z) in guesses.items()}
        report.append(score(a,{"published_hidden":a.anchor,**fitted},"fitting",STEPS[-1],j))
        raw=pd.concat(report,ignore_index=True)
        raw.to_csv(folder/"leads.csv.gz",index=False,compression=GZIP)
        pd.DataFrame(ledger).to_csv(folder/"draws.csv",index=False,header=False)
        save(folder,source=f"{filestamp(path)}",auxiliary_issue=projected.name,auxiliary_sha256=filestamp(projected),
             windows_fitting=len(a.obs),windows_held=len(b.obs),fold=int(j))
        complete.append(raw)
        print("Strong hidden fresh-state fold",j,len(b.obs),flush=True)
    physical=join_competitors(pd.concat(complete,ignore_index=True))
    physical.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    scores=summary(physical)
    scores.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code={k:filestamp(HERE/k) for k in ("train_fresh_state.py","fresh_state.py","STATE_PROTOCOL.md")},
         nested=filestamp(NESTED/"receipt.json"),seed=SEED,auxiliary_updates=3*3*384,
         main_updates=3*len(ARMS)*STEPS[-1],new_native_denoises=0,new_confirmation_opened=0)
    selection=scores.query('checkpoint==384 and metric=="mse" and reference in ["published_hidden","parallel_motion","parallel_fresh"]')
    print(selection[["arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


if __name__=="__main__":
    run()
