"""Score frozen temporal and full-frequency decoders on known forcing files."""

from pathlib import Path

import pandas as pd
import torch

from analyze_alignment import render
from build_issue import aux_full, short_forecasts
from episode_data import Support
from fit_cylinder_state import verify_clock
from history_basis import native_defaults
from kinematics_data import digest
from motion_controls import SEEDS
from objective_joint_lead import restore as restore_prior
from physical_metrics import rows
from run_innovations import KEYS, read_json, write
from score_joint_lead import paired
from score_motion_study import PLOTS, REFERENCES
from score_prefix import tensor_hash
from train_joint_lead import HERE as PREVIOUS, JointPanel
from train_lead_transition import Issued
from train_prefix import COMPRESS, configure
import train_residual_motion as lag
import train_spatial_band_motion as band
from transfer_relative import CACHE, DEST, LOCK, PREVIOUS as PRIOR, PRIOR_CACHE, get

OUT=lag.HERE/"forcing_extension"
EMPIRICAL=("shrink_detail","history_linear_detail")
ARMS=(*lag.ARMS,*band.ARMS,*EMPIRICAL)


def freeze():
    OUT.mkdir(exist_ok=True)
    p=read_json(DEST/"issued.json")
    assert p["freeze"]==digest(LOCK)
    manifest=dict(code=digest(Path(__file__)),observations=digest(DEST/"issued.json"),
                  labels=digest(PRIOR/"target.json"),source_previous=digest(PREVIOUS/"forcing_extension/receipt.json"),
                  selected=600,lag={str(s):digest(lag.OUT/str(s)/"freeze.json") for s in SEEDS},
                  band={str(s):digest(band.OUT/str(s)/"freeze.json") for s in SEEDS},
                  previously_used=True,independent_confirmation_opened=0,new_native_denoises=0)
    f=OUT/"freeze.json"
    if f.exists():
        assert read_json(f)==manifest
    else:
        write(f,manifest)
    return p


@torch.no_grad()
def fit_scales(seed,bundle):
    fit=JointPanel("fit",seed)
    fit.prepare(bundle,proxy=False)
    fit.target()
    w,h,y=[band.haar(v)[:,:,1:].double() for v in (fit.base,fit.h,fit.truth)]
    axes=(1,4,5)
    stats=torch.stack((w.square().mean(axes),h.square().mean(axes),(w*h).mean(axes),
                      (w*y).mean(axes),(h*y).mean(axes)),dim=-1)
    acc={}
    for rate in (1,2):
        mask=fit.rates.eq(rate)
        # The registered fit has the same number of windows per original file and rate.
        counts=fit.idx[fit.idx.rate.eq(rate)].groupby("file").size()
        assert counts.nunique()==1
        s=stats[mask].mean(0)
        a,b,c,wy,hy=s.unbind(-1)
        m=torch.stack((a,c,c,b),-1).unflatten(-1,(2,2))
        damp=(a+b).clamp_min(1e-14)*.01
        alpha=torch.linalg.solve(m+damp[...,None,None]*torch.eye(2,device=m.device,dtype=m.dtype),
                                 torch.stack((wy,hy),-1)[...,None])[...,0]
        coeff=(wy/a.clamp_min(1e-14)).clamp(0,1.5)
        acc[rate]=(coeff.cpu().float(),alpha.cpu().float())
    return acc


def recompose(low_only,wide,history,scales,index):
    l=band.haar(low_only)[:,:,:1]
    w,h=[band.haar(p)[:,:,1:] for p in (wide,history)]
    a=torch.stack([scales[int(r)][0] for r in index.rate],dim=0)[:,None,:,:,None,None]
    b=torch.stack([scales[int(r)][1] for r in index.rate],dim=0)
    b=b[:,None,:,:,None,None]
    return dict(shrink_detail=band.reconstruct(torch.cat((l,w*a),dim=2)),
                history_linear_detail=band.reconstruct(torch.cat((l,w*b[...,0]+h*b[...,1]),dim=2)))


@torch.no_grad()
def issue(record):
    archive=get(CACHE/(record["freeze"][:20]+"-issued.pt"),record["sha256"])
    x=archive["x"].cuda()
    idx=pd.DataFrame(archive["meta"])
    rates=x.new_tensor(idx.rate.to_numpy())
    assert idx.file.nunique()==13 and len(idx)==52
    native_defaults()
    support=Support()
    past=torch.cat([short_forecasts(v.contiguous(),support) for v in x.split(8)]).cuda()
    aux=torch.cat([aux_full(v.contiguous(),support) for v in x.split(8)]).cuda()
    report,scales={},{}
    for seed in SEEDS:
        f=Issued(seed)
        temp=lag.restore(seed)
        models=band.restore(seed)
        baseline=restore_prior(seed,("free",))["free"]
        manual=fit_scales(seed,f)
        scales[str(seed)]={str(k):{"shrink":a.tolist(),"line":b.tolist()} for k,(a,b) in manual.items()}
        base=archive["prediction"][str(seed)]
        a,h,b=[base[k].cuda() for k in ("strong_native","strict_history","native")]
        pool={k:[] for k in (*lag.ARMS,*band.ARMS,"free_boundary","wide")}
        for j in range(0,len(x),8):
            s=slice(j,j+8)
            u=f.readout(x[s],a[s],h[s],b[s],aux[s],rates[s],past[s])
            q,t,w,d=[u[k] for k in ("proxy","tokens","base","history")]
            pool["free_boundary"].append(baseline(q,t,w,d,"free")[0])
            pool["wide"].append(w)
            for arm,m in temp.items():
                pool[arm].append(m(q,t,w,d,"free")[0])
            common,native,history=band.edge_features(w,b[s],h[s],x[s])
            for arm,m in models.items():
                choice=history if arm=="full_proxy" else native
                if arm=="full_shift":
                    choice=choice.roll(11,dims=-1)
                pool[arm].append(m(torch.cat((q,common,choice),dim=1),t,w,d,arm)[0])
        result={k:torch.cat(v).cpu() for k,v in pool.items()}
        result.update(recompose(result["low_only"],result["wide"],h.cpu(),manual,idx))
        report[seed]=result
    write(OUT/"issued.json",dict(freeze=digest(OUT/"freeze.json"),files=int(idx.file.nunique()),windows=len(idx),
          source_details=scales,forecast_sha256={str(s):{k:tensor_hash(k,v) for k,v in f.items()} for s,f in report.items()},
          new_native_denoises=0,independent_confirmation_opened=0))
    return report,idx,x.cpu()


@torch.no_grad()
def score(forecasts,idx,x):
    r=read_json(PRIOR/"target.json")
    data=get(PRIOR_CACHE/r["target_path"],r["target_sha256"])
    y=data["y"]
    for k in ("file","rate","origin","boundary","member"):
        assert idx[k].tolist()==[v[k] for v in data["rows"]]
    verify_clock(idx,dict(x=x,y=y))
    meta=idx[list(KEYS)].to_dict("records")
    r=pd.DataFrame([dict(z,seed=s) for s,f in forecasts.items() for k,v in f.items()
                    for z in rows(meta,k,v,y,f["wide"])]).assign(panel="forcing_extension")
    previous=PREVIOUS/"forcing_extension"
    record=read_json(previous/"receipt.json")
    q=previous/"physical_leads.csv.gz"
    assert digest(q)==record["products"][q.name]
    t=pd.read_csv(q)
    keys=[*KEYS,"seed","lead"]
    for k in ("free_boundary","wide"):
        a=r[r.arm.eq(k)].set_index(keys).mse.sort_index()
        b=t[t.arm.eq(k)].set_index(keys).mse.reindex(a.index)
        assert b.notna().all() and (a-b).abs().max()<1e-7
    refs=t[t.arm.isin(set(REFERENCES)-{"free_boundary","wide"})]
    raw=pd.concat((r,refs),ignore_index=True)
    frame=raw.groupby([*KEYS,"seed","arm"]).lead
    assert frame.size().eq(20).all() and frame.nunique().eq(20).all()
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=COMPRESS)
    bands=pd.concat([band.band_rows(idx,v,y,k).assign(seed=s) for s,f in forecasts.items()
                     for k,v in f.items()],ignore_index=True)
    bands.to_csv(OUT/"bands.csv.gz",index=False,compression=COMPRESS)
    coeff=["low","horizontal","vertical","diagonal"]
    b=bands.groupby(["lag","arm","file"])[coeff].mean().groupby(level=["lag","arm"]).mean()
    b["detail"]=b[coeff[1:]].sum(1)
    b["whole"]=b.low+b.detail
    b.to_csv(OUT/"band_summary.csv")
    full=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),
                    late5=raw.mse.where(raw.lead.ge(16)))
    pairs=paired(full,(*ARMS,"free_boundary"))
    pairs.to_csv(OUT/"paired.csv",index=False)
    c=raw.groupby(["rate","file","arm","lead"]).mse.mean().groupby(level=["rate","arm","lead"]).mean().reset_index()
    c.to_csv(OUT/"curves.csv",index=False)
    for r,p in c.groupby("rate"):
        labels={k:v for k,v in PLOTS.items() if k in p.arm.unique()}
        render(p.pivot(index="lead",columns="arm",values="mse"),labels,OUT/f"rate{r}")
    paths=("physical_leads.csv.gz","bands.csv.gz","band_summary.csv","paired.csv","curves.csv",
           *(p.name for p in sorted(OUT.glob("*.png"))))
    write(OUT/"receipt.json",dict(code=digest(Path(__file__)),freeze=digest(OUT/"freeze.json"),
          issue=digest(OUT/"issued.json"),target=digest(PRIOR/"target.json"),new_native_denoises=0,
          independent_confirmation_opened=0,previously_used=True,physical_leads=len(raw),
          products={p:digest(OUT/p) for p in paths}))
    f=pairs[pairs.seed.eq(0)&pairs.scope.eq("whole")&pairs.rate.eq("all")&
            pairs.arm.isin(("full","vector"))&pairs.reference.isin(("low_only","magnitude","free_boundary",
                        "full_proxy","full_shift","shrink_detail","history_linear_detail","fit_blend"))&
            pairs.metric.isin(("mse","first","lag1","lag4"))]
    print(f[["metric","arm","reference","effect_pct","file_lo","file_hi"]].round(3).to_string(index=False),flush=True)


if __name__=="__main__":
    configure()
    score(*issue(freeze()))
