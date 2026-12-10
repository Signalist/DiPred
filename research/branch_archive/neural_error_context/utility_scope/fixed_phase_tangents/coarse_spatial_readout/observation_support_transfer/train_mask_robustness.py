"""Fit the source-only missing observation controls at the published strong point."""

import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from innovation_assay import long_rows, measures
from score_innovation_assay import files, shared_clock
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp
import train_coverage as original

from reference_data import ids_allowed, measured
from strong_measured import joined, packet, OOF
from mask_robust_model import MaskResidual, MODES, derive, set_visibility, source_corruption
from support_utility import past_fields, truths


HERE=Path(__file__).resolve().parent
OBSM=HERE/"mask_fit"
PREVIOUS=HERE.parent/"local_reference_utility"
STEPS=(128,384)
SEED=42


def one(p,axis=None):
    x,b,h,a=(v.cuda() for v in (p.obs,p.native,p.history,p.anchor))
    rate=torch.as_tensor(p.meta.rate.to_numpy(),device=x.device)
    if axis is None:
        valid=torch.ones_like(x[:,0],dtype=torch.bool)
    else:
        x,valid=source_corruption(x,axis)
    return derive(x,b,h,a,rate,valid),valid


def take(q,ids):
    return {k:v[ids] for k,v in q.items()}


def usage(clean,affected,ids,mode):
    batch=take(clean,ids)
    if mode!="clean_control":
        for k,v in affected.items():
            batch[k][2:]=v[ids[2:]]
    return set_visibility(batch,mode)


def train(clean,affected,y,draws,scale,mode,folder):
    torch.manual_seed(SEED)
    m=MaskResidual().cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.002)
    a=usage(clean,affected,torch.arange(4,device="cuda"),mode)
    assert torch.equal(m(**a),a["anchor"])
    train=[]
    t=perf_counter()
    for step,picks in enumerate(draws,1):
        i=torch.as_tensor(picks,device="cuda")
        opt.zero_grad(set_to_none=True)
        q=usage(clean,affected,i,mode)
        f=m(**q)
        errors=(f-y[i]).square().mean((1,3,4))
        loss=errors.mean()
        (loss/scale).backward()
        norms=[original.gradient(x) for x in (m,m.encoder,m.predict)]
        if step==2:
            assert all(float(x)>0 for x in norms)
        assert torch.isfinite(loss)
        delta=(f-q["anchor"]).square().mean()
        train.append([step,loss.item(),errors[:,0].mean().item(),errors[:,:5].mean().item(),
                      errors[:,-5:].mean().item(),delta.item(),*[x.item() for x in norms]])
        opt.step()
        if step in STEPS:
            folder.mkdir(exist_ok=True,parents=True)
            torch.save(m.state_dict(),folder/f"step{step}.pt")
    cols=("update","mse","first","early5","late5","energy","gradient","encoder_grad","decode_grad")
    pd.DataFrame(train,columns=cols).to_csv(folder/"train.csv",index=False)
    save(folder,seconds=perf_counter()-t,seed=SEED,mode=mode,updates=len(draws),
         trainable_parameters=sum(x.numel() for x in m.parameters()),new_native_denoises=0,new_confirmation_opened=0)


@torch.no_grad()
def score(folder,p,mode,step):
    trusted(folder/f"{mode}",f"step{step}.pt")
    model=MaskResidual().cuda().eval()
    model.load_state_dict(torch.load(folder/mode/f"step{step}.pt",map_location="cpu",weights_only=True))
    return torch.cat([model(**set_visibility(take(p,slice(a,a+12)),mode)).cpu()
                      for a in range(0,len(p["anchor"]),12)])


def rows_for(meta,site,step,points,y,valid):
    base=points["frozen_direct"]
    return pd.concat([long_rows(meta,SEED,site,arm,measures(y,v,valid,base,v-base)).assign(checkpoint=step)
                      for arm,v in points.items()],ignore_index=True)


def summary(raw):
    out=[]
    q=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),
                 late5=raw.mse.where(raw.lead.ge(16)))
    for (site,step),p in q.groupby(["scope","checkpoint"]):
        ranges=[("full",p),*((f"rate{k}",r) for k,r in p.groupby("rate"))]
        for clock,r in ranges:
            columns=("mse","first","early5","late5","mean_field","dynamic","lag1","lag4")
            t=files(r,["arm"],columns)
            for metric in columns:
                m=t[metric].unstack("arm")
                for a,b in (("gaps_and_visibility","clean_control"),("gaps_and_visibility","random_gaps"),
                            ("random_gaps","clean_control"),*((x,k) for x in MODES for k in
                                                             ("frozen_direct","ordinary_ridge","measured_mean"))):
                    if a in m and b in m:
                        out.append(dict(scope=site,checkpoint=step,clock=clock,metric=metric,arm=a,reference=b,
                                        **boot(m[[a,b]],gain)))
    return pd.DataFrame(out)


def run():
    setup()
    torch.set_num_threads(4)
    frozen_source=trusted(OOF,"nested_groups.csv")
    cache=Path(os.environ.get("DIPRED_CONTROLLED_TRANSFER_CACHE","/tmp/dipred-controlled-transfer-v1"))
    path=cache/frozen_source["pack"]
    assert filestamp(path)==frozen_source["pack_sha256"] and frozen_source["no_stored_future_targets"]
    z=torch.load(path,map_location="cpu",weights_only=True)
    stored=measured()
    all_=joined(stored)
    outputs=[]
    for j,fold in enumerate(z["folds"]):
        fit=packet(fold["source"],fold["source_issue"],all_)
        held=packet(fold["outer"],fold["outer_issue"],stored[fold["scope"]])
        i,removed=ids_allowed(fit,held)
        assert len(i)==len(fit.obs)
        a,full=one(fit)
        corrupted,source_valid=one(fit,83001+j)
        p,source_mask=one(held)
        tested,held_valid=one(held,122308+j)
        assert 0<float((~source_valid).float().mean())<.08 and float((~held_valid).float().mean())<.08
        y=fit.target.cuda()
        scale=float((a["anchor"]-y).square().mean())
        draws=original.draws(fit.meta,SEED,STEPS[-1])
        folder=OBSM/str(j)
        for mode in MODES:
            train(a,corrupted,y,draws,scale,mode,folder/mode)
        y=held.target
        valid=torch.ones_like(y[:,:1])
        data=[]
        for scope,record in (("clean",p),("source_mask_stress",tested)):
            for step in STEPS:
                pred={m:score(folder,record,m,step) for m in MODES}
                refs={**held.references,"frozen_direct":held.anchor}
                data.append(rows_for(held.meta,fold["scope"]+"_"+scope,step,{**pred,**refs},y,valid))
        parts=pd.concat(data,ignore_index=True)
        parts.to_csv(folder/"leads.csv.gz",index=False,compression=GZIP)
        pd.DataFrame(draws).to_csv(folder/"draws.csv",index=False,header=False)
        save(folder,fold=j,scope=fold["scope"],source_anchor=frozen_source["pack_sha256"],excluded=removed,
             training_mask_fraction=float((~source_valid).float().mean()),
             matched_source_stress_mask_fraction=float((~held_valid).float().mean()),updates=len(STEPS) and 1152,
             new_native_denoises=0,new_confirmation_opened=0)
        outputs.append(parts)
        print("strong measured fold trained",j,fold["scope"],flush=True)
    # Old facility issue uses actual past measurement validity. No model fitting occurs here.
    raw,field,mask,lawful,prior=past_fields()
    x,b,h,a=[field[k].cuda() for k in ("observed","native","history","anchor")]
    rate=torch.full((len(x),),2,device="cuda")
    p=derive(x,b,h,a,rate,mask.cuda())
    ratio=field["velocity_ratio"]
    meta=pd.DataFrame(raw["rows"]).assign(rate=2,boundary=lambda t:t.origin)
    fields={}
    for step in STEPS:
        corrected={k:score(OBSM/"3",p,k,step)/ratio for k in MODES}
        fields[step]={**corrected,"frozen_direct":a.cpu()/ratio,
                      **{j:raw["shared"][j] for j in ("native","simple_refit","ordinary_ridge")}}
    # Save older facility forecasts before opening the separate target.
    from support_utility import LOCAL,TAG
    issued=LOCAL/f"source-mask-fit-local-{TAG}.pt"
    torch.save(fields,issued)
    target,target_id=truths()
    for step,pred in fields.items():
        outputs.append(rows_for(meta,"poitiers_real_mask",step,pred,target["y"],target["mask"][:,None]))
    data=pd.concat(outputs,ignore_index=True)
    data.to_csv(OBSM/"leads.csv.gz",index=False,compression=GZIP)
    table=summary(data)
    table.to_csv(OBSM/"paired.csv",index=False)
    save(OBSM,code=filestamp(__file__),model_code=filestamp(HERE/"mask_robust_model.py"),
         protocol=filestamp(HERE/"MASK_TRAINING_PROTOCOL.md"),poitiers_masks=lawful["masks_sha256"],
         issued=filestamp(issued),poitiers_targets=target_id,optimizer_updates=4*len(MODES)*STEPS[-1],
         new_native_denoises=0,new_confirmation_opened=0)
    print(table.query('checkpoint==384 and clock=="full" and metric=="mse"').round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
