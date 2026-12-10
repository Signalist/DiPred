"""Cross-fit real auxiliary issues by operating group and run the matched controls."""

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
from generator import MODES, draw, fit, issue
from generator_corrector import ANCHORS, ARMS, SupportResidual, features, issue_head, observed_context, select
from innovation_assay import long_rows, measures
from reference_data import ids_allowed, measured, slices
from score_innovation_assay import files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp
from strong_measured import OOF, joined, packet
from train_coverage import gradient


HERE=Path(__file__).resolve().parent
OUT=HERE/"fit"
SEED=42
GENERATOR_STEPS=384
STEPS=(128,384)
CACHE=Path(os.environ.get("DIPRED_MATCHED_GENERATOR_CACHE","/tmp/dipred-matched-generator-support-v1"))


def field_inputs(p):
    dt=torch.as_tensor(p.meta.dt.to_numpy(),device="cuda",dtype=p.obs.dtype)
    return p.obs.cuda(),dt


def partition(meta):
    groups=sorted(meta.group.unique(),key=lambda g:hashlib.sha256(f"short:{g}".encode()).hexdigest())
    assert len(groups)>=4
    return [np.flatnonzero(meta.group.isin(groups[k::2]).to_numpy()) for k in (0,1)]


def cut_and_issue(source,probe,folder,generator_seed):
    x,dt=field_inputs(source)
    held,held_dt=field_inputs(probe)
    ledger=draw(source.meta,GENERATOR_STEPS,generator_seed)
    roles={}
    for mode in MODES:
        net=fit(mode,x,source.target.cuda(),dt,ledger,folder/mode,generator_seed,sorted(source.meta.group.unique()))
        roles[mode]=issue(net,held,held_dt)
    return roles


def crossfit(allowed,held,folder):
    result={k:[torch.zeros_like(allowed.obs),torch.zeros((len(allowed.obs),2,2,4,*allowed.obs.shape[-2:]))]
            for k in MODES}
    coverage=np.zeros(len(allowed.obs),dtype=int)
    notes=[]
    for j, row in enumerate(partition(allowed.meta)):
        boundary=slices(allowed,row)
        perm,exclusion=ids_allowed(allowed,boundary)
        assert len(perm)>0
        fit_source=slices(allowed,perm)
        parts=cut_and_issue(fit_source,boundary,folder/f"inner{j}",SEED+j)
        for mode,(full,short) in parts.items():
            result[mode][0][row]=full.cpu()
            result[mode][1][row]=short.cpu()
        coverage[row]+=1
        notes.append(dict(inner=j,fit_groups=sorted(map(int,fit_source.meta.group.unique())),issued_groups=sorted(map(int,boundary.meta.group.unique())),
                          fit_windows=len(perm),issued_windows=len(row),excluded=exclusion))
    assert (coverage==1).all()
    real=cut_and_issue(allowed,held,folder/"outer",SEED)
    return {k:tuple(z) for k,z in result.items()}, {k:tuple(z.cpu() for z in w) for k,w in real.items()}, notes


def lawful(p,pack):
    obs,native,history,point=(q.cuda() for q in (p.obs,p.native,p.history,p.anchor))
    rate=torch.as_tensor(p.meta.rate.to_numpy(),device=obs.device)
    aux={k:pair[0].cuda() for k,pair in pack.items()}
    supports={k:pair[1].cuda() for k,pair in pack.items()}
    return (obs,native,history,rate,aux,observed_context(obs,supports)), {**aux,"strong":point}


def fit_head(f, v, y, draws, arm, folder):
    torch.manual_seed(SEED)
    net=SupportResidual().cuda()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.002)
    scale=float((f["anchor"]-y).square().mean())
    first=select(f,arm,slice(0,4))
    assert torch.equal(net(**first),first["anchor"])
    logs=[]; result={}
    start=perf_counter()
    for i,draw_indices in enumerate(draws,1):
        ix=torch.as_tensor(draw_indices,device="cuda")
        chosen=select(f,arm,ix)
        optimizer.zero_grad(set_to_none=True)
        issued=net(**chosen)
        errors=(issued-y[ix]).square().mean((1,3,4))
        loss=errors.mean()
        (loss/scale).backward()
        norms=[gradient(m).item() for m in (net.encode,net.out)]
        assert np.isfinite([loss.item(),*norms]).all()
        if i==2:
            assert min(norms)>0
        logs.append((i,loss.item(),errors[:,0].mean().item(),errors[:,:5].mean().item(),
                     errors[:,-5:].mean().item(),(issued-chosen["anchor"]).square().mean().item(),*norms))
        optimizer.step()
        if i in STEPS:
            folder.mkdir(exist_ok=True,parents=True)
            torch.save(net.state_dict(),folder/f"step{i}.pt")
            result[i]=issue_head(net,v,arm)
    columns=["step","mse","first","early5","late5","energy","encoder_grad","decoder_grad"]
    pd.DataFrame(logs,columns=columns).to_csv(folder/"train.csv",index=False)
    save(folder,params=sum(q.numel() for q in net.parameters()),updates=len(draws),seed=SEED,seconds=perf_counter()-start)
    return result,issue_head(net,f,arm)


def scores(p,folder,role,step,reference,metrics_by_arm,panel,fold):
    valid=torch.ones_like(p.target[:,:1])
    vals=[]
    for arm,point in metrics_by_arm.items():
        axes=measures(p.target,point,valid,reference,point-reference)
        vals.append(long_rows(p.meta,SEED,panel,arm,axes).assign(checkpoint=step,role=role,fold=fold,reference=folder))
    return pd.concat(vals,ignore_index=True)


def context_inventory(p,pack,role,fold,scope):
    x=p.obs
    short_truth=torch.stack([x[:, :, j:j+4] for j in (8,12)],1)
    raw=pack["latest"][1]-pack["mean"][1]
    early=[pair[1]-short_truth for pair in pack.values()]
    energies=[e.square().mean((1,2,3,4,5)) for e in early]
    correlation=(early[0]*early[1]).mean((1,2,3,4,5))/(energies[0]*energies[1]).sqrt().clamp_min(1e-12)
    return p.meta.assign(fold=fold,scope=scope,role=role,mse_latest=energies[0].numpy(),mse_mean=energies[1].numpy(),
                         short_separation=raw.square().mean((1,2,3,4,5)).numpy(),short_error_cosine=correlation.numpy(),
                         long_separation=(pack["latest"][0]-pack["mean"][0]).square().mean((1,2,3,4)).numpy())


def summary(q):
    v=q[q.role.eq("held")]
    v=v.assign(first=v.mse.where(v.lead.eq(1)),early5=v.mse.where(v.lead.le(5)),late5=v.mse.where(v.lead.ge(16)))
    columns=["mse","first","early5","late5","dynamic","mean_field","lag1","lag4"]
    rows=[]
    for keys,df in v.groupby(["scope","checkpoint","reference"]):
        cohort,step,ref=keys
        study=files(df,["arm"],columns)
        for metric in columns:
            m=study[metric].unstack("arm")
            fit_names=[k for k in ARMS if k in m]
            for model in fit_names:
                for base in ["base","amplitude","motion","shifted_latest","latest","mean","native","simple_refit","ordinary_ridge","empirical"]:
                    if base!=model and base in m:
                        rows.append(dict(scope=cohort,checkpoint=step,reference=ref,metric=metric,
                                         arm=model,compared_to=base,**boot(m[[model,base]],gain)))
    return pd.DataFrame(rows)


def run():
    setup()
    torch.set_num_threads(4)
    proof=trusted(OOF,"nested_groups.csv")
    cache=Path(os.environ.get("DIPRED_CONTROLLED_TRANSFER_CACHE","/tmp/dipred-controlled-transfer-v1"))
    path=cache/proof["pack"]
    assert proof["no_stored_future_targets"] and proof["pack_sha256"]==filestamp(path)
    dataset=torch.load(path,map_location="cpu",weights_only=True)
    measured_sets=measured()
    total=joined(measured_sets)
    CACHE.mkdir(exist_ok=True,parents=True)
    outputs=[]; inventories=[]
    for j,fold in enumerate(dataset["folds"]):
        scope=fold["scope"]
        allowed=packet(fold["source"],fold["source_issue"],total)
        held=packet(fold["outer"],fold["outer_issue"],measured_sets[scope])
        ix,excluded=ids_allowed(allowed,held)
        assert len(ix)==len(allowed.obs)
        folder=OUT/str(j)
        crossed,new,groups=crossfit(allowed,held,folder/"auxiliaries")
        inventory=[context_inventory(p,b,k,j,scope) for p,b,k in ((allowed,crossed,"fitting"),(held,new,"held"))]
        inventories.extend(inventory)
        pd.concat(inventory,ignore_index=True).to_csv(folder/"auxiliary_separation.csv",index=False)
        name=CACHE/f"measured-aux{j}-{proof['pack_sha256'][:12]}.pt"
        torch.save(dict(fitting=crossed,held=new),name)
        f,fa=lawful(allowed,crossed)
        h,ha=lawful(held,new)
        ledger=draw(allowed.meta,STEPS[-1],SEED)
        pd.DataFrame(ledger).to_csv(folder/"correction_draws.csv",index=False,header=False)
        data=[]
        for reference in ANCHORS:
            def params(x,anchors):
                obs,native,hist,rate,aux,ctx=x
                return features(obs,native,hist,anchors[reference],rate,aux,ctx)
            base,query=params(f,fa),params(h,ha)
            candidates={k:fit_head(base,query,allowed.target.cuda(),ledger,k,folder/reference/k) for k in ARMS}
            controls={**held.references,"base":ha[reference].cpu(),"frozen_strong":ha["strong"].cpu(),
                      "aux_latest":ha["latest"].cpu(),"aux_mean":ha["mean"].cpu()}
            for step in STEPS:
                guessed={k:d[step] for k,(d,_) in candidates.items()}
                data.append(scores(held,reference,"held",step,controls["base"],{**guessed,**controls},scope,j))
            fitted={k:d for k,(_,d) in candidates.items()}
            data.append(scores(allowed,reference,"fitting",STEPS[-1],fa[reference].cpu(),
                               {**fitted,"base":fa[reference].cpu()},scope,j))
        frame=pd.concat(data,ignore_index=True)
        frame.to_csv(folder/"leads.csv.gz",index=False,compression=GZIP)
        save(folder,fold=j,scope=scope,excluded=excluded,inner_groups=groups,
             auxiliary_issue=name.name,auxiliary_sha256=filestamp(name),windows_source=len(allowed.obs),windows_held=len(held.obs),
             issue_proof=proof["pack_sha256"],new_native_denoises=0,new_confirmation_opened=0)
        outputs.append(frame)
        print("Matched generator fold",j,scope,flush=True)
    results=pd.concat(outputs,ignore_index=True)
    results.to_csv(OUT/"leads.csv.gz",index=False,compression=GZIP)
    tests=summary(results)
    tests.to_csv(OUT/"paired.csv",index=False)
    pd.concat(inventories,ignore_index=True).to_csv(OUT/"auxiliary_separation.csv",index=False)
    save(OUT,code={k:filestamp(HERE/k) for k in ("run_generator_support.py","generator.py","generator_corrector.py","PROTOCOL.md")},
         seed=SEED,issue_proof=proof["pack_sha256"],auxiliary_updates=4*3*len(MODES)*GENERATOR_STEPS,
         corrector_updates=4*len(ANCHORS)*len(ARMS)*STEPS[-1],new_native_denoises=0,new_confirmation_opened=0)
    main=tests.query('checkpoint==384 and metric=="mse" and arm in ["latest","mean"] and compared_to in ["latest","mean","motion","amplitude","base"]')
    print(main[["scope","reference","arm","compared_to","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


if __name__=="__main__":
    run()
