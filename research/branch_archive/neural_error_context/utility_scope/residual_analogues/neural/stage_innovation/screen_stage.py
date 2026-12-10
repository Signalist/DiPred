"""Fit and verify matched signed-stage directions on physically bound measured issues."""

import json

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired, render
from archive_stage import matching_bank
from band_basis import BANDS, bands, join, tile, untile
from episode_data import Support
from fit_material import METRICS
from kinematics_data import digest
from measured_overlap import IDENT
from physical_metrics import rows
from projected_phase import short_issues
from stage_directions import ARMS, BASE, HERE, band_design, group, normal, prepare, pressure, project, q_basis, solve, ungroup, visibility_weight
from visible_contrast import HERE as FINE

OUT=HERE/"screen"
BENCH=(BASE,"native","ordinary_logit","ordinary_ridge","linear","strong_direct","strong_state_history","empirical")
DISPLAY=dict(native="Native DiPred",simple_refit="SimpleRes",ordinary_logit="Ordinary",midpoint="Fixed midpoint",
             stage_aligned="Signed denoising updates",stage_space_wrong="Space mismatch",stage_time_wrong="Lead mismatch",
             stage_support_wrong="Support mismatch",physical_steps="Final physical updates")


def trials(data,visible):
    src=prepare(data,visible)
    y=bands(data["y"]-.5*(data[BASE]+data["ordinary_logit"]))
    coefficients={arm:[] for arm in ARMS}
    for i,find in enumerate(y):
        sets,_,_=band_design(src,i)
        target=group(tile(find))
        for arm,x in sets.items():
            coefficients[arm].append(solve(*normal(x,target)))
    return coefficients


def oracle(data,visible):
    src=prepare(data,visible)
    y=bands(data["y"]-.5*(data[BASE]+data["ordinary_logit"]))
    delta={arm:[] for arm in ARMS}
    raw=[]
    for i,find in enumerate(y):
        sets,template,_=band_design(src,i)
        target=group(tile(find))
        energy=target.square().flatten(1).sum(dim=1)
        cleaned={}
        for arm,x in sets.items():
            subspace=q_basis((x[...,0],x[...,1]))
            part=target-project(target,subspace).float()
            cleaned[arm]=part
            delta[arm].append(untile(ungroup(part,template),find))
        raw.append((energy, {k:(target-v).square().flatten(1).sum(1) for k,v in cleaned.items()}))
    return {k:join(v) for k,v in delta.items()},raw


def score(role,truth,idx,est,probe,ledger):
    midpoint=.5*(truth[BASE]+truth["ordinary_logit"])
    meta=idx[list(IDENT)].to_dict("records")
    many={k:truth[k] for k in BENCH}
    many["midpoint"]=midpoint
    many.update({k:midpoint+z for k,z in est.items()})
    many.update({"oracle_"+k:midpoint+z for k,z in probe.items()})
    metrics=[]
    for arm,out in many.items():
        metrics.extend(rows(meta,arm,out,truth["y"],midpoint))
    frame=pd.DataFrame(metrics)
    fields=tuple(ledger)
    dimension=midpoint[0].numel()
    bands_raw=[]
    for i,item in enumerate(fields):
        reference,methods=item
        for arm,error in methods.items():
            arrays=torch.stack((reference,error),dim=-1).cpu().numpy()/dimension
            bands_raw.append(pd.concat((idx[list(IDENT)].reset_index(drop=True),pd.DataFrame(arrays,columns=["baseline","mse"])),axis=1)
                             .assign(band=BANDS[i],arm=arm,role=role))
    return frame,pd.concat(bands_raw,ignore_index=True)


def report(table,by_band):
    assert not table.duplicated([*IDENT,"arm","lead"]).any()
    assert table.groupby([*IDENT,"arm"]).lead.nunique().eq(20).all()
    table.to_csv(OUT/"physical_leads.csv.gz",index=False)
    by_band.to_csv(OUT/"oracle_band_windows.csv",index=False)
    clip=table.assign(first=table.mse.where(table.lead.eq(1)),early5=table.mse.where(table.lead.le(5)),
                      late5=table.mse.where(table.lead.ge(16)))
    keys=["role","domain","file","rate","arm"]
    files=clip.groupby(keys)[list(METRICS)].mean().reset_index()
    files.to_csv(OUT/"physical_files.csv",index=False)
    stats=[]
    for role,g in files.groupby("role"):
        for arm in (*ARMS,*("oracle_"+v for v in ARMS)):
            for ref in sorted(set(g.arm)-{arm}):
                case=g[g.arm.isin((arm,ref))]
                for metric in METRICS[:8]:
                    detail=paired(case,metric,"arm",arm,ref)
                    stats.append(dict(role=role,arm=arm,reference=ref,metric=metric,**detail))
    pd.DataFrame(stats).to_csv(OUT/"paired.csv",index=False)
    q=clip.groupby([*keys,"lead"]).mse.mean().groupby(level=["role","arm","lead"]).mean().reset_index()
    q.to_csv(OUT/"curves.csv",index=False)
    for role,g in q.groupby("role"):
        curve=g.pivot(index="lead",columns="arm",values="mse")
        assert list(curve.index)==list(range(1,21))
        render(curve,DISPLAY,OUT/role)


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True)
    data,idx,verifier,identity=matching_bank()
    data["support"]=short_issues(data["x"],Support())
    visible=visibility_weight(data["x"].device)
    train=idx.role.eq("fit").to_numpy()
    w=trials({k:v[train] for k,v in data.items()},visible)
    all_raw,details,gaps=[],[],[]
    for role,group in idx.groupby("role"):
        ix=group.index.to_numpy()
        x={k:v[ix] for k,v in data.items()}
        obs={k:v for k,v in x.items() if k!="y"}
        values,gap=pressure(obs,w,visible)
        estimate,bands_raw=oracle(x,visible)
        g,detail=score(role,x,group.reset_index(drop=True),values,estimate,bands_raw)
        all_raw.append(g)
        details.append(detail)
        gaps.append(gap)
    long=pd.concat(all_raw,ignore_index=True)
    report(long,pd.concat(details,ignore_index=True))
    verifier.to_csv(OUT/"binding.csv",index=False)
    manifest=dict(code=digest(HERE/"screen_stage.py"),directions=digest(HERE/"stage_directions.py"),
                  native_loader=digest(HERE/"archive_stage.py"),visibility=digest(FINE/"visibility"/"receipt.json"),
                  identity=identity,training_issues=int(train.sum()),held_issues=int((~train).sum()),
                  projection_max_normalized_overlap=max(gaps),physical_leads=len(long),
                  weights={arm:[v.tolist() for v in fit] for arm,fit in w.items()},
                  native_calls=0,independent_confirmation_opened=0)
    (OUT/"receipt.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print("Fit signed stage directions and scored",len(long),"actual physical lead errors",flush=True)


if __name__=="__main__":
    main()
