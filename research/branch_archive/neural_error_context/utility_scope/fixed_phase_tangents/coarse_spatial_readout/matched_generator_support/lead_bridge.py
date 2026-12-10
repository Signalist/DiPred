"""Controlled support-age/lead-length probe on the same issued measured auxiliary models."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from generator import MODES, load
from generator_corrector import _vectors, _unit
from innovation_assay import long_rows, measures
from local_corrector import expand, pool
from reference_data import slices
from run_generator_support import CACHE, HERE, OUT as MATCHED, field_inputs, partition
from score_innovation_assay import files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp
from strong_measured import OOF, joined, measured, packet


OUT=HERE/"lead_bridge"
TASKS={"internal_leads1_4":(16,(8,12),4),"external_leads1_4_old":(20,(8,12),4),
       "external_leads1_4_fresh":(20,(12,16),4),"external_leads1_20_fresh":(20,(12,16),20)}
ARMS=("amplitude","motion","latest","mean")


@torch.no_grad()
def extra(net_dir, data):
    x,dt=field_inputs(data)
    out={}
    for k in MODES:
        net=load(net_dir/k,k)
        point, support=[],[]
        for q,r in zip(x.split(12),dt.split(12)):
            forecast=net(q[:,:,:16],r,4)
            # Identical archived prefix-to-suffix call for the two diagnostic roles.
            point.append(forecast.cpu())
            support.append(forecast.cpu())
        out[k]=(torch.cat(point),torch.cat(support))
    return out


def addition(p,v,root):
    all_obs=p.obs
    new={k:torch.zeros_like(all_obs[:,:,:4]) for k in MODES}
    for j,ix in enumerate(partition(p.meta)):
        validate=slices(p,ix)
        out=extra(root/f"inner{j}",validate)
        for k,pair in out.items():
            new[k][ix]=pair[0]
    outer={k:values[0] for k,values in extra(root/"outer",v).items()}
    return new,outer


@torch.no_grad()
def design(p, cached, updated, spec, anchor):
    length,cuts,horizon=spec
    obs=p.obs.cuda()
    prefix=obs[:,:,:length]
    future=(p.target.cuda()[:,:,:horizon] if length==20 else obs[:,:,length:length+horizon])
    points={k:(cached[k][0].cuda()[:,:,:horizon] if length==20 else updated[k].cuda()) for k in MODES}
    center=points[anchor]
    observed=torch.stack([prefix[:,:,t:t+4] for t in cuts],1)
    past=torch.stack([prefix[:,:,t-1:t] for t in cuts],1)
    known={k:torch.stack([updated[k].cuda() if t==16 else cached[k][1][:,(t-8)//4].cuda() for t in cuts],1) for k in MODES}
    moments={k:_vectors(observed-known[k]) for k in MODES}
    d=_vectors(observed-past)
    scales=prefix.square().mean((1,2,3,4),keepdim=True).sqrt().clamp_min(.003)
    local=[pool((points[k]-prefix[:,:,-1:])/scales) for k in MODES]
    sizes=torch.cat([q.square().sum(2).sqrt() for q in moments.values()],1)/scales
    hist=[pool((prefix[:,:,-1:]-prefix[:,:,-2:-1])/scales),
          pool((prefix[:,:,-1:]-prefix.mean(2,keepdim=True))/scales),
          pool((prefix.diff(dim=2).square().mean((1,2),keepdim=True)).sqrt()/scales),
          sizes]
    same=torch.cat([v.expand(-1,-1,horizon,-1,-1) for v in hist],1)
    rate=torch.as_tensor(p.meta.rate.to_numpy(),device=obs.device,dtype=obs.dtype)[:,None,None,None,None]
    lead=torch.arange(1,horizon+1,device=obs.device,dtype=obs.dtype)[None,None,:,None,None]
    clock=(rate*lead/40).expand(-1,-1,-1,*same.shape[-2:])
    inputs=torch.cat([*local,same,clock],1).asinh()
    z={"amplitude":torch.zeros_like(d),"motion":_unit(d),**{k:_unit(v) for k,v in moments.items()}}
    row={k:torch.cat([inputs,v.flatten(1,2).expand(-1,-1,horizon,-1,-1)],dim=1) for k,v in z.items()}
    return row,center,future,scales


@torch.no_grad()
def solve(data,p,arm,folder):
    variables,point,y,scale=data
    s=variables[arm]
    x=s.movedim(1,-1).reshape(-1,s.shape[1]).double()
    z=pool((y-point)/scale).movedim(1,-1).reshape(-1,2).double()
    counts=p.meta.groupby("file").file.transform("size")
    cases=torch.as_tensor(1/counts.to_numpy(),device=x.device,dtype=x.dtype)
    multiplier=cases.repeat_interleave(s.shape[2]*s.shape[3]*s.shape[4])
    mean=torch.einsum("n,nk->k",multiplier,x)/multiplier.sum()
    var=torch.einsum("n,nk->k",multiplier,(x-mean).square())/multiplier.sum()
    normal=var.clamp_min(1e-6).sqrt()
    a=torch.cat([torch.ones_like(x[:,:1]),(x-mean)/normal],1)
    aw=a*multiplier[:,None]
    gram=aw.T@a
    penalty=torch.eye(len(gram),dtype=gram.dtype,device=gram.device)*multiplier.sum()*.01
    penalty[0,0]=0
    beta=torch.linalg.solve(gram+penalty,aw.T@z)
    vals=(mean,normal,beta)
    folder.mkdir(exist_ok=True,parents=True)
    torch.save([t.cpu() for t in vals],folder/f"{arm}.pt")
    return vals


@torch.no_grad()
def evaluate(data,weights,arm):
    q,p,y,s=data
    x=q[arm].movedim(1,-1).double()
    mean,normal,beta=weights
    a=torch.cat([torch.ones_like(x[...,:1]),(x-mean)/normal],dim=-1)
    delta=(a@beta).movedim(-1,1)
    return p+expand(delta.float())*s


def long_result(p,x,task,ref,fold):
    raw,base,target,scale=x
    valid=torch.ones_like(target[:,:1])
    # The existing twenty-frame dynamic evaluator is used only in the full physical task.
    if target.shape[2]==20:
        states={c:{m:z.cpu() for m,z in measures(target,y,valid,base,y-base).items()}
                for c,y in raw.items()}
        packed=[long_rows(p.meta,42,p.meta.panel.iloc[0],arm,q).assign(task=task,ref=ref,fold=fold) for arm,q in states.items()]
        return pd.concat(packed,ignore_index=True)
    final=[]
    for arm,y in raw.items():
        t=(target-y).square().mean((1,3,4)).cpu().numpy()
        frame=p.meta[["file","group","origin","boundary","rate"]].loc[p.meta.index.repeat(4)].reset_index(drop=True)
        frame=frame.assign(scope=p.meta.panel.iloc[0],arm=arm,lead=np.tile(np.arange(1,5),len(p.obs)),mse=t.reshape(-1),
                           task=task,ref=ref,fold=fold,seed=42)
        final.append(frame)
    return pd.concat(final,ignore_index=True)


def run():
    setup()
    torch.set_num_threads(4)
    note=trusted(OOF,"nested_groups.csv")
    base=Path(os.environ.get("DIPRED_CONTROLLED_TRANSFER_CACHE","/tmp/dipred-controlled-transfer-v1"))
    data_path=base/note["pack"]
    assert filestamp(data_path)==note["pack_sha256"]
    data=torch.load(data_path,map_location="cpu",weights_only=True)
    stored=measured()
    total=joined(stored)
    results=[]
    for j,fold in enumerate(data["folds"]):
        fit=packet(fold["source"],fold["source_issue"],total)
        val=packet(fold["outer"],fold["outer_issue"],stored[fold["scope"]])
        code=trusted(MATCHED/str(j),"leads.csv.gz")
        aux=CACHE/code["auxiliary_issue"]
        assert filestamp(aux)==code["auxiliary_sha256"]
        issues=torch.load(aux,map_location="cpu",weights_only=True)
        fresh,more=addition(fit,val,MATCHED/str(j)/"auxiliaries")
        for task,spec in TASKS.items():
            for ref in MODES:
                active=design(fit,issues["fitting"],fresh,spec,ref)
                held=design(val,issues["held"],more,spec,ref)
                choices={k:evaluate(held,solve(active,fit,k,OUT/str(j)/task/ref),k) for k in ARMS}
                _,baseline,target,scale=held
                results.append(long_result(val,({"base":baseline,**choices},baseline,target,scale),task,ref,j))
        print("Lead bridge fold",j,fold["scope"],flush=True)
    scores=pd.concat(results,ignore_index=True)
    scores.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    comparisons=[]
    for (scope,task,ref),p in scores.groupby(["scope","task","ref"]):
        for name,cur in (("all",p),("first",p[p.lead.eq(1)])):
            t=files(cur,["arm"],["mse"]).mse.unstack("arm")
            other="mean" if ref=="latest" else "latest"
            for arm,b in [(ref,c) for c in ("base","motion","amplitude",other)]:
                comparisons.append(dict(scope=scope,task=task,ref=ref,range=name,arm=arm,reference=b,**boot(t[[arm,b]],gain)))
    report=pd.DataFrame(comparisons)
    report.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=filestamp(__file__),protocol=filestamp(HERE/"LEAD_BRIDGE_PROTOCOL.md"),
         source=note["pack_sha256"],optimized_ridge_models=len(TASKS)*len(MODES)*len(ARMS)*len(data["folds"]),
         new_native_denoises=0,new_confirmation_opened=0)
    print(report.query('range=="all" and reference=="motion"')[["scope","task","ref","effect_pct","file_lo","file_hi"]].to_string(index=False))


if __name__=="__main__":
    run()
