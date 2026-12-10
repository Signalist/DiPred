"""Score the frozen 20-frame replay and diagnose state, direction, and first-frame bias."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from analyze_alignment import paired, render
from kinematics_data import digest
from learned_basis import TILE_H, TILE_W, field_from, tiles
from physical_metrics import rows
from neural_frozen_archive import (ARMS, HERE, PREVIOUS, REFERENCES, REGISTERED, RESET, SEEDS, STRONG,
                    cache_file, fingerprint, read, require, source_paths, writes)

HEAD="native_recurrent"
WITH_SEEDS=(*ARMS,RESET,*PREVIOUS)
METRICS=("mse","dynamic","mean_field","lag1","lag4","first","early5","late5",
         "fluctuation","fluct_corr","energy","dot")
KEY=["role","domain","panel","group","file","rate","boundary","origin","member"]


def load():
    freeze=read(HERE/"freeze.json")
    issue=read(HERE/"issue.json")
    source,tag,target,truth_sha=source_paths()
    assert digest(HERE/"freeze.json")==issue["freeze"] and issue["target_opened_for_issue"] is False
    assert tag==freeze["source_issue_sha256"]==issue["source_issue_sha256"]
    native=torch.load(require(source,tag),map_location="cpu",weights_only=False)
    model=torch.load(require(cache_file(),issue["cache_sha256"]),map_location="cpu",weights_only=False)
    assert native["rows"]==model["rows"] and len(model["rows"])==36
    all_keys=[*KEY,"time_observed","time_first_target","time_last_target","dt"]
    y=torch.load(require(target,truth_sha),map_location="cpu",weights_only=False)
    assert truth_sha==freeze["source_target_sha256"]
    assert len(y["rows"])==36 and torch.equal(y["y"][::2,:,1::2],y["y"][1::2,:,:10])
    for obs,truth,vel in zip(model["rows"],y["rows"],y["y"]):
        assert all(obs[k]==truth[k] for k in all_keys)
        assert truth["target_sha256"]==fingerprint(vel)
    doc=read(REGISTERED/"content_audit.json")
    assert doc["matches"]==0
    known=native["prediction"]
    p={k:known[k] for k in REFERENCES}
    p.update({f"{a}__{s}":known[f"{a}__{s}"] for a in PREVIOUS for s in SEEDS})
    p.update(model["prediction"])
    return y["y"],model["rows"],p


def tags_from(meta):
    return [{k:v[k] for k in KEY} for v in meta]


def scores(y,meta,p):
    out=[]
    for k,field in p.items():
        name,*seed=k.split("__",1)
        out.extend(dict(row,seed=int(seed[0]) if seed else 0) for row in rows(meta,name,field,y,p[STRONG]))
    raw=pd.DataFrame(out)
    assert len(raw)==36*20*(len(REFERENCES)+len(WITH_SEEDS)*len(SEEDS))
    assert not raw.duplicated([*KEY,"arm","seed","lead"]).any()
    assert raw.groupby([*KEY,"arm","seed"]).lead.size().eq(20).all()
    assert np.isfinite(raw[["mse","energy","dot","dynamic","lag1","lag4"]]).all().all()
    raw.to_csv(HERE/"physical_leads.csv.gz",index=False)
    return raw


def comparisons(x, label, dims=(), refs=None, metrics=METRICS[:8]):
    if refs is None:
        refs=sorted(set(x.arm)-{HEAD})
    slices=[((),x)] if not dims else x.groupby(list(dims) if len(dims)>1 else dims[0])
    result=[]
    for k,g in slices:
        identity=dict(zip(dims,k if isinstance(k,tuple) else (k,)))
        for b in refs:
            f=g[g.arm.isin((HEAD,b))]
            for m in metrics:
                if not f[m].notna().all():
                    continue
                s=paired(f,m,"arm",HEAD,b)
                if s:
                    v=f.groupby(["file","arm"])[m].mean().unstack("arm")
                    result.append(dict(identity,panel_comparison=label,reference=b,metric=m,**s,
                                       candidate_absolute=v[HEAD].mean(),reference_absolute=v[b].mean(),
                                       files_better=(v[HEAD]<v[b]).sum()))
    return result


def paper_figures(raw):
    legends=dict(native="Native DiPred",simple_refit="Frozen SimpleRes",prior_final="Frozen strong point",
                 native_recurrent="Native recurrent",native_parallel="Matched parallel",
                 history_recurrent="History recurrent",displaced_recurrent="Displaced Native",
                 native_material="Previous moving", history_standalone="Prior history-only")
    col=["rate","file","lead","arm"]
    curves=raw.groupby([*col,"seed"]).mse.mean().groupby(level=col).mean().groupby(
        level=["rate","lead","arm"]).mean().reset_index()
    curves.to_csv(HERE/"curves.csv",index=False)
    for rate,g in curves.groupby("rate"):
        table=g.pivot(index="lead",columns="arm",values="mse")
        assert table.index.tolist()==list(range(1,21))
        render(table,legends,HERE/f"frozen_controlled_rate{rate}")
    imgs=list(HERE.glob("frozen_controlled_*.png"))
    assert len(imgs)==4
    for path in imgs:
        with Image.open(path) as im:
            assert im.width*2==im.height*5


def summaries(raw):
    q=raw.copy()
    q["first"]=q.mse.where(q.lead.eq(1))
    q["early5"]=q.mse.where(q.lead.le(5))
    q["late5"]=q.mse.where(q.lead.ge(16))
    w=q.groupby([*KEY,"arm","seed"])[list(METRICS)].mean().reset_index()
    f=w.groupby([*KEY,"arm"])[list(METRICS)].mean().reset_index()
    keep=["role","domain","file","panel","group","rate","arm"]
    files=f.groupby(keep)[list(METRICS)].mean().reset_index()
    files.to_csv(HERE/"physical_files.csv",index=False)
    out=comparisons(files,"all_rates")
    out+=comparisons(files,"per_rate",("rate",))
    out+=comparisons(f.assign(origin_band=np.where(f.boundary.eq(38),"initial","late")),
                     "per_origin",("origin_band","rate"),metrics=("mse","first","early5","late5"))
    entry=["role","domain","file","group","rate","arm","seed"]
    per=w.groupby(entry)[list(METRICS)].mean().reset_index()
    for seed in SEEDS:
        comp=per[per.seed.isin((0,seed))].assign(trial_seed=seed)
        out+=comparisons(comp,"seed_sensitivity",("trial_seed","rate"),metrics=("mse","first"))
    for group in sorted(files.group.unique()):
        part=files[files.group.ne(group)].assign(excluded_reynolds=group)
        out+=comparisons(part,"leave_one_reynolds",("excluded_reynolds","rate"),
                         refs=(STRONG,"native_parallel","history_recurrent","displaced_recurrent",RESET),
                         metrics=("mse",))
    known=HERE.parents[3]
    fit=read(known/"sim_fit_lineage.json")
    original=read(known/"sim_validation_lineage.json")
    def groups(receipt):
        return {int(v["file"].split("_")[0]) for v in receipt["files"]
                if v["domain"]=="numerical_controlled_cylinder" and v["unique"]}
    old_fit,old_dev=groups(fit),groups(original)
    assert set(files.group)<=old_fit|old_dev and old_fit.isdisjoint(old_dev)
    panel=files.assign(reynolds_previous=np.where(files.group.isin(old_fit),"source_fit","source_development"))
    out+=comparisons(panel,"reynolds_exposure",("reynolds_previous","rate"),
                     refs=(STRONG,"native_parallel","history_recurrent","displaced_recurrent"),metrics=("mse",))
    same=q[(q.rate.eq(1)&q.lead.mod(2).eq(0))|(q.rate.eq(2)&q.lead.le(10))].copy()
    same["physical_lead"]=np.where(same.rate.eq(1),same.lead//2,same.lead)
    same=same.groupby([*KEY,"arm","physical_lead"]).mse.mean().reset_index()
    same.to_csv(HERE/"clock_leads.csv",index=False)
    assert set(same.physical_lead)==set(range(1,11))
    out+=comparisons(same,"same_physical_clock",("rate",),metrics=("mse",))
    pd.DataFrame(out).to_csv(HERE/"physical_paired.csv",index=False)
    paper_figures(raw)


def arithmetic(e,d):
    dims=(1,3,4)
    risk=e.square().mean(dims)
    power=d.square().mean(dims)
    dot=(e*d).mean(dims)
    actual=(e-d).square().mean(dims)
    assert torch.allclose(actual,risk+power-2*dot,rtol=5e-5,atol=2e-9)
    orientation=dot/(risk*power).clamp_min(1e-24).sqrt()
    return torch.stack((risk,actual,power,dot,orientation),dim=-1)


def vectors_table(values,meta):
    stats=pd.DataFrame(values.reshape(-1,5).numpy(),columns=["reference_mse","mse","power","dot","cosine"])
    repeat=pd.DataFrame(meta).loc[pd.DataFrame(meta).index.repeat(20)].reset_index(drop=True)
    stats["lead"]=np.tile(np.arange(1,21),len(meta))
    return pd.concat((repeat,stats),axis=1)


def matching(y,meta,p):
    e=y-p[STRONG]
    frame=[]
    inactive=0
    variance=[]
    for s in SEEDS:
        deltas={a:p[f"{a}__{s}"]-p[STRONG] for a in ARMS}
        parts={k:tiles(v) for k,v in deltas.items()}
        radius={k:x.square().sum((3,5,6),keepdim=True).sqrt() for k,x in parts.items()}
        eligible=torch.stack([z>1e-12 for z in radius.values()]).all(0)
        common=torch.stack(tuple(radius.values())).mean(0)*eligible
        inactive+=int((~eligible).sum())
        for a,d in deltas.items():
            resized=field_from(parts[a]*common/radius[a].clamp_min(1e-12))
            values=arithmetic(e,resized)
            variance.append(values[:,:,2])
            frame.append(vectors_table(values,meta).assign(seed=s,arm=a))
    stack=torch.stack(variance).reshape(len(SEEDS),len(ARMS),36,20)
    relative=(stack.amax(1)-stack.amin(1))/stack.amax(1).clamp_min(1e-12)
    measure=float(relative.max())
    assert measure<2e-6, measure
    table=pd.concat(frame,ignore_index=True)
    table.to_csv(HERE/"equal_energy_leads.csv.gz",index=False)
    index=["role","domain","file","rate","arm","lead"]
    values=table.groupby(index)[["mse","reference_mse","power","dot","cosine"]].mean().reset_index()
    values["first"]=values.mse.where(values.lead.eq(1))
    values["early5"]=values.mse.where(values.lead.le(5))
    values["late5"]=values.mse.where(values.lead.ge(16))
    comparisons_ = comparisons(values,"tile_energy_match",("rate",),
                                metrics=("mse","power","dot","first","early5","late5"))
    pd.DataFrame(comparisons_).to_csv(HERE/"equal_energy_paired.csv",index=False)
    return inactive,measure,len(table)


def first_region(y,meta,p):
    e=(y-p[STRONG])[:,:,0]
    rr,cc=torch.meshgrid(torch.arange(32),torch.arange(64),indexing="ij")
    seam=(rr.remainder(TILE_H).eq(0)|rr.remainder(TILE_H).eq(TILE_H-1)|
          cc.remainder(TILE_W).eq(0)|cc.remainder(TILE_W).eq(TILE_W-1))
    edge=(rr.eq(0)|rr.eq(31)|cc.eq(0)|cc.eq(63))
    out=[]
    for seed in SEEDS:
        for mode in (STRONG,*ARMS,RESET):
            pred=p[STRONG] if mode==STRONG else p[f"{mode}__{seed}"]
            d=(pred-p[STRONG])[:,:,0]
            for label,mask in (("interior",~seam),("tile_seam",seam&~edge),("domain_edge",edge),("all",torch.ones_like(seam))):
                x=e[:,:,mask]
                w=d[:,:,mask]
                cells=int(mask.sum())
                metrics=torch.stack((x.square().mean((1,2)),(x-w).square().mean((1,2)),
                                     w.square().mean((1,2)),(x*w).mean((1,2))),dim=-1).numpy()
                v=pd.DataFrame(metrics,columns=["reference_mse","mse","power","dot"])
                base=pd.DataFrame(meta)
                out.append(pd.concat((base,v),axis=1).assign(arm=mode,seed=seed,region=label,spatial_cells=cells))
    frame=pd.concat(out,ignore_index=True)
    frame.to_csv(HERE/"first_frame_regions.csv",index=False)
    dims=["role","domain","file","rate","arm","region","spatial_cells"]
    file=frame.groupby(dims)[["reference_mse","mse","power","dot"]].mean().reset_index()
    file["risk_excess"]=file.mse-file.reference_mse
    file.to_csv(HERE/"first_region_file.csv",index=False)
    summ=file.groupby(["rate","arm","region","spatial_cells"])[["reference_mse","mse","power","dot","risk_excess"]].mean()
    summ.assign(risk_excess_weighted=summ.risk_excess*summ.index.get_level_values("spatial_cells")/2048).to_csv(
        HERE/"first_region_summary.csv")


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    y,t,p=load()
    meta=tags_from(t)
    raw=scores(y,meta,p)
    summaries(raw)
    inactive,error,n=matching(y,meta,p)
    first_region(y,meta,p)
    stamp=dict(code=digest(Path(__file__)),original_freeze=digest(HERE/"freeze.json"),
               issue=digest(HERE/"issue.json"),target_archive_verified=True,physical_lead_rows=len(raw),
               energy_matched_rows=n,energy_match_empty_cells=inactive,max_relative_energy_difference=error,
               held_file_count=9,exact_common_physical_targets=180,frozen_seeds=list(SEEDS),training_updates=0,
               new_native_calls=0,confirmation_opened=0)
    writes(HERE/"score_receipt.json",stamp)
    print("Verified",len(raw),"physical leads,",n,"matched-energy leads and",stamp["exact_common_physical_targets"],
          "identical target times.",flush=True)


if __name__=="__main__":
    main()
