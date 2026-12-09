"""Measure actual correction utility by past visibility and intervene on missing inputs."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from differential_data import Support
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp

from issue_local import issue


HERE=Path(__file__).resolve().parent
PREVIOUS=HERE.parent/"local_reference_utility"
ARCHIVE=HERE.parents[2]/"material_innovation"/"vorticity_balance"/"independent_cylinder"
LOCAL=Path(os.environ.get("DIPRED_INDEPENDENT_CYLINDER_CACHE","/tmp/dipred-independent-cylinder-v1"))
OUT=HERE/"region_results"
TAG=filestamp(ARCHIVE/"registration.json")[:20]
SEEDS=(42,7,109)
REGIONS=("edge","past_missing","near_missing","fully_observed")
ARMS=("direct_raw","direct_signed","direct_shifted")
LEADS=20


def regions(mask):
    h,w=mask.shape[-2:]
    edge=torch.ones((1,h,w),dtype=torch.bool)
    edge[:,2:-2,2:-2]=False
    missing=~mask.all(1)
    patch=F.max_pool2d(missing[:,None].float(),5,stride=1,padding=2)[:,0].bool()
    layers=dict(edge=edge.expand_as(missing),past_missing=~edge&missing,
                near_missing=~edge&patch&~missing,fully_observed=~edge&~patch)
    assert torch.stack(list(layers.values())).sum(0).eq(1).all()
    return layers


def past_fields():
    issue_note=json.loads((ARCHIVE/"issue.json").read_text())
    registration=filestamp(ARCHIVE/"registration.json")
    f=LOCAL/f"{TAG}-issued.pt"
    assert not issue_note["labels_read"] and filestamp(f)==issue_note["issued_tensor"]
    old=torch.load(f,map_location="cpu",weights_only=False)
    assert "y" not in old
    note=json.loads((HERE/"observed_masks"/"receipt.json").read_text())
    assert note["past_fingerprint"]==filestamp(f) and note["registration"]==registration
    path=LOCAL/note["mask_file"]
    assert note["masks_sha256"]==filestamp(path) and note["future_values_read"]==0
    mask=torch.load(path,map_location="cpu",weights_only=True)["valid"]
    proof=json.loads((PREVIOUS/"poitiers_reference"/"receipt.json").read_text())
    ref=LOCAL/proof["cache"]
    assert filestamp(ref)==proof["sha256"] and not proof["future_values_read"]
    a=torch.load(ref,map_location="cpu",weights_only=False)
    assert torch.equal(a["observed"],old["x"])
    return old,a,mask,note,proof


def truths():
    meta=json.loads((ARCHIVE/"target.json").read_text())
    archive=LOCAL/f"{TAG}-labels.pt"
    assert filestamp(archive)==meta["labels"] and meta["issue"]==filestamp(ARCHIVE/"issue.json")
    return torch.load(archive,map_location="cpu",weights_only=True),meta["labels"]


def known_predictions():
    receipt=trusted(PREVIOUS/"poitiers_transfer","leads.csv.gz")
    f=LOCAL/f"local-strong-reference-{TAG}.pt"
    assert filestamp(f)==receipt["issued"]
    return torch.load(f,map_location="cpu",weights_only=True),receipt


@torch.no_grad()
def fill_history(x,mask):
    """Local interpolation is a same-weight diagnostic. Keep every valid observation fixed."""
    flat=x.transpose(1,2).flatten(0,1).contiguous()
    supported=mask.flatten(0,1)[:,None]
    present=supported.clone()
    filled=flat.clone()
    filter=torch.ones((2,1,3,3),dtype=flat.dtype)
    for _ in range(4):
        denominator=F.conv2d(present.float(),filter[:1],padding=1)
        numerator=F.conv2d(filled*present,filter,padding=1,groups=2)
        available=(denominator>0)&~present
        filled=torch.where(available,numerator/denominator.clamp_min(1),filled)
        present|=available
    assert torch.equal(filled[supported.expand_as(flat)],flat[supported.expand_as(flat)])
    edits=filled-flat
    # Shuffle complete two-velocity displacement vectors only within their incomplete past frame.
    reassign=torch.zeros_like(edits)
    for ix in range(len(flat)):
        missing=~supported[ix,0]
        j=int(missing.sum())
        if j>0:
            reassign[ix,:,missing]=edits[ix,:,missing].roll(j//2+1,dims=1)
    torch.testing.assert_close(edits.square().sum((1,2,3)),reassign.square().sum((1,2,3)),atol=1e-7,rtol=2e-6)
    alternate=flat+reassign
    assert torch.equal(alternate[supported.expand_as(flat)],flat[supported.expand_as(flat)])
    restore=lambda q:q.reshape(len(x),LEADS,*q.shape[1:]).transpose(1,2).contiguous()
    return restore(filled),restore(alternate),dict(past_cells_changed=int(edits.abs().sum(1).ne(0).sum()),
                                                prior_cells_missing=int((~supported).sum()),
                                                finite_field_rms=float(edits.square().mean().sqrt()))


def apply_history(a,mask):
    x=a["observed"]
    repl,perm,receipt=fill_history(x,mask)
    helper=Support()
    changed={}
    ratio=a["velocity_ratio"]
    notes={}
    for seed in SEEDS:
        fn=PREVIOUS/"strong_measured"
        path=fn/"3" if seed==42 else fn/"replication"/str(seed)/"3"
        for m in ("direct_raw","direct_signed"):
            root=path/m
            trusted(root,"step384.pt")
            w=root/"step384.pt"
            notes[f"{seed}/{m}"]=filestamp(w)
            for mode,observed in (("interpolated",repl),("permuted",perm)):
                q=dict(observed=observed,native=a["native"],history=a["history"],anchor=a["anchor"],
                       rate=torch.full((len(x),),2))
                changed[seed,f"{m}_{mode}"]=issue(w,m,q,helper)/ratio
    receipt["weights"]=notes
    return changed,receipt


def physical(y,p,b,valid,regions_):
    """Per-region and per-lead decompositions on the original target scoring mask."""
    r=y-b
    d=p-b
    actual=(y-p).square().mean(1)
    fields={"mse":actual,"base":r.square().mean(1),"twice_alignment":2*(r*d).mean(1),"energy":d.square().mean(1)}
    area=valid.sum((2,3))
    assert area.min()>0
    outcomes={}
    for name,m in regions_.items():
        v=valid&m[:,None]
        support=v.sum((2,3))
        measures={k:(u*v).sum((2,3),dtype=torch.float64)/area for k,u in fields.items()}
        common=v.all(1)
        shared_area=common.sum((1,2)).clamp_min(1)
        e=y-p
        mean=e.mean(2,keepdim=True)
        mean_field=(mean.squeeze(2).square()*common[:,None]).sum((1,2,3))/(2*shared_area)
        dynamic=((e-mean).square()*common[:,None,None]).sum((1,2,3,4))/(40*shared_area)
        lag={}
        for j in (1,4):
            a=v[:,j:]&v[:,:-j]
            amount=a.sum((1,2,3)).double()
            w=e[:,:,j:]-e[:,:,:-j]
            lag[f"lag{j}"]=(w.square().mean(1)*a).sum((1,2,3))/amount.clamp_min(1)
            lag[f"lag{j}"]=torch.where(amount>0,lag[f"lag{j}"],torch.full_like(amount,torch.nan))
        measures["net"]=measures["twice_alignment"]-measures["energy"]
        torch.testing.assert_close(measures["base"]-measures["mse"],measures["net"],atol=5e-10,rtol=2e-5)
        bounds=dict(valid_fraction=support/area,mean_field=mean_field,dynamic=dynamic,**lag)
        outcomes[name]=(measures,bounds)
    for k,u in fields.items():
        z=sum(m[k] for m,_ in outcomes.values())
        torch.testing.assert_close(z,(u*valid).sum((2,3),dtype=torch.float64)/area,atol=1e-13,rtol=1e-12)
    return outcomes


def rows_for(meta,outcome,seed,arm):
    rows=[]
    keys=["file","group","origin","actual_dt_s","source_equivalent_dt_s"]
    t=meta[keys].loc[meta.index.repeat(LEADS)].reset_index(drop=True)
    for name,(q,m) in outcome.items():
        cols={}
        for k,v in {**q,**m}.items():
            cols[k]=v.numpy().reshape(-1) if v.ndim==2 else np.repeat(v.numpy(),LEADS)
        rows.append(t.assign(lead=np.tile(np.arange(1,21),len(meta)),seed=seed,arm=arm,region=name,**cols))
    return pd.concat(rows,ignore_index=True)


def summarize(raw):
    rows=[]
    all_=raw.assign(range=np.where(raw.lead<=5,"early5",np.where(raw.lead>=16,"late5","middle")))
    cols=["mse","base","twice_alignment","energy","net","valid_fraction","mean_field","dynamic","lag1","lag4"]
    for name,p in (("full",all_),*((name,d) for name,d in all_.groupby("range"))):
        per_window=p.groupby(["group","file","origin","seed","arm","region"])[cols].mean().reset_index()
        per_file=per_window.groupby(["group","file","seed","arm","region"])[cols].mean().reset_index()
        mean=per_file.groupby(["arm","region"],as_index=False)[cols].mean()
        mean["range"]=name
        rows.append(mean)
    return pd.concat(rows,ignore_index=True)


def compare(raw):
    table=raw.groupby(["group","file","origin","seed","arm","lead"])[["mse","base","twice_alignment","energy","net"]].sum().reset_index()
    q=table.assign(first=table.mse.where(table.lead.eq(1)),early5=table.mse.where(table.lead.le(5)),
                   late5=table.mse.where(table.lead.ge(16)))
    keys=["mse","first","early5","late5","twice_alignment","energy","net"]
    rows=[]
    m=q.groupby(["group","file","seed","arm"])[keys].mean().groupby(level=["group","file","arm"]).mean()
    for metric in keys[:4]:
        mats=m[metric].unstack("arm")
        for a in ("direct_raw","direct_signed"):
            for x,y in ((a,"frozen_direct"),(a,"ordinary_ridge"),(f"{a}_interpolated",a),
                        (f"{a}_permuted",a),(f"{a}_interpolated",f"{a}_permuted")):
                if x in mats and y in mats:
                    stats=boot(mats[[x,y]],gain)
                    rows.append(dict(metric=metric,arm=x,reference=y,**stats))
    return pd.DataFrame(rows)


def run():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--intervene",action="store_true")
    args=cli.parse_args()
    setup()
    torch.set_num_threads(4)
    raw,a,mask,note,ref=past_fields()
    issued,prior=known_predictions()
    info={}
    if args.intervene:
        additions,info=apply_history(a,mask)
        issued.update(additions)
    OUT.mkdir(exist_ok=True)
    fp=None
    if args.intervene:
        file=LOCAL/f"observation-support-interventions-{TAG}.pt"
        torch.save(additions,file)
        fp=filestamp(file)
    evaluation,cert=truths()
    y,valid=evaluation["y"],evaluation["mask"]
    a0=a["anchor"]/a["velocity_ratio"]
    partitions=regions(mask)
    meta=pd.DataFrame(raw["rows"]).assign(actual_dt_s=.10,source_equivalent_dt_s=.036)
    results=[]
    for seed in SEEDS:
        core={"frozen_direct":a0,"ordinary_ridge":raw["shared"]["ordinary_ridge"]}
        variants={arm:p for (s,arm),p in issued.items() if s==seed}
        for arm,forecast in {**core,**variants}.items():
            results.append(rows_for(meta,physical(y,forecast,a0,valid,partitions),seed,arm))
    data=pd.concat(results,ignore_index=True)
    data.to_csv(OUT/"regional_leads.csv.gz",index=False,compression=GZIP)
    summary=summarize(data)
    summary.to_csv(OUT/"regional_summary.csv",index=False)
    whole=compare(data)
    whole.to_csv(OUT/"paired.csv",index=False)
    previous=PREVIOUS/"poitiers_transfer"
    archived=pd.read_csv(previous/"leads.csv.gz")
    keys=["file","group","origin","lead","seed","arm"]
    ordinary=data[data.arm.isin((*ARMS,"ordinary_ridge","frozen_direct"))].groupby(keys,as_index=False).mse.sum()
    tap=ordinary.merge(archived,on=keys,validate="one_to_one")
    assert len(tap)==len(ordinary)
    np.testing.assert_allclose(tap.mse_x,tap.mse_y,atol=5e-9,rtol=3e-6)
    save(OUT,code=filestamp(__file__),protocol=filestamp(HERE/"PROTOCOL.md"),observed_mask=note["masks_sha256"],
         earlier_frozen=ref["sha256"],earlier_issued=prior["issued"],interventions=fp,stress=info,targets=cert,
         windows=len(y),source_files=meta.file.nunique(),frozen_score_error=float((tap.mse_x-tap.mse_y).abs().max()),
         updates=0,new_native_denoises=0,new_confirmation_opened=0)
    print(whole.query('metric=="mse"').round(6).to_string(index=False),flush=True)
    print(summary.query('range=="full" and arm=="direct_raw"').round(7).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
