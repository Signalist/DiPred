"""Frozen replay on the registered same-facility forcing extension."""

from pathlib import Path

import pandas as pd
import torch

from analyze_alignment import render
from boundary_control import ARMS as BOUNDARY, OUT as BOUNDARY_OUT, model as boundary_model
from build_issue import aux_full, short_forecasts
from decompose_leads import OUT as DECOMP, apply_rate
from episode_data import Support
from fit_cylinder_state import verify_clock
from history_basis import native_defaults
from kinematics_data import digest
from lead_transition_model import ARMS
from motion_controls import SEEDS
from physical_metrics import rows
from run_innovations import KEYS, read_json, write
from sampling_context.score_context import METRICS, boot, gain
from score_innovations import shared_clock
from score_lead_transition import LABELS, paired
from score_prefix import tensor_hash
from train_lead_transition import HERE, OUT, Issued, restore
from train_prefix import COMPRESS, configure
from transfer_relative import CACHE, DEST, LOCK, PREVIOUS, PRIOR_CACHE, get

RESULT=HERE/"forcing_extension"


def freeze():
    RESULT.mkdir(exist_ok=True)
    pins=read_json(DEST/"issued.json")
    assert digest(LOCK)==pins["freeze"]
    spec=dict(code=digest(Path(__file__)),original_issue=digest(DEST/"issued.json"),
              original_target=digest(PREVIOUS/"target.json"),clock=digest(DECOMP/"receipt.json"),
              models={str(s):digest(OUT/str(s)/"freeze.json") for s in SEEDS},
              boundary={str(s):digest(BOUNDARY_OUT/str(s)/"freeze.json") for s in SEEDS},checkpoint=600,
              previously_used=True,independent_confirmation_opened=0,new_native_denoises=0)
    path=RESULT/"freeze.json"
    if path.exists():
        assert read_json(path)==spec
    else:
        write(path,spec)
    return pins


@torch.no_grad()
def issue(pins):
    archive=get(CACHE/(pins["freeze"][:20]+"-issued.pt"),pins["sha256"])
    x=archive["x"].cuda()
    idx=pd.DataFrame(archive["meta"])
    assert idx.file.nunique()==13 and len(idx)==52
    rates=x.new_tensor(idx.rate.to_numpy())
    clocks=read_json(DECOMP/"receipt.json")["source_fit_clock"]
    native_defaults()
    helper=Support()
    past=torch.cat([short_forecasts(v.contiguous(),helper) for v in x.split(8)]).cuda()
    aux=torch.cat([aux_full(v.contiguous(),helper) for v in x.split(8)]).cuda()
    folds={}
    for s in SEEDS:
        inputs=archive["prediction"][str(s)]
        a,h,b=[inputs[k].cuda() for k in ("strong_native","strict_history","native")]
        models=restore(s)
        models.update({arm:boundary_model(s,arm) for arm in BOUNDARY})
        f=Issued(s,stack=True)
        pool={k:[] for k in (*ARMS,*BOUNDARY,"wide","stacked")}
        for j in range(0,len(x),8):
            sl=slice(j,j+8)
            u=f.readout(x[sl],a[sl],h[sl],b[sl],aux[sl],rates[sl],past[sl])
            pool["wide"].append(u["base"])
            pool["stacked"].append(u["stack"])
            for k,m in models.items():
                key="proxy" if k in ("edge_proxy",*BOUNDARY) else "current"
                forecast=m(u[key],u["tokens"],u["base"],u["history"],k)[0]
                pool[k].append(forecast)
        points={k:torch.cat(v).cpu() for k,v in pool.items()}
        c=pd.Series({(int(r),i+1):v for r,vals in clocks[str(s)].items() for i,v in enumerate(vals)})
        points["fit_clock"]=apply_rate(c,idx,points["stacked"],points["wide"])
        for k in ("native","simple_refit","strong_native","free_convex"):
            points[k]=inputs[k]
        folds[s]=points
    output={str(s):{k:tensor_hash(k,v) for k,v in p.items()} for s,p in folds.items()}
    write(RESULT/"issued.json",dict(freeze=digest(RESULT/"freeze.json"),files=int(idx.file.nunique()),
          windows=len(idx),observed_only_sha256=output,new_native_denoises=0,independent_confirmation_opened=0))
    return folds,idx,x.cpu()


def attribution(meta,points,y,seed):
    base=points["wide"]
    axes=(1,3,4)
    source=points["wide"]-points["stacked"]
    source_energy=source.square().mean(axes,keepdim=True).clamp_min(1e-18)
    out=[]
    for control,candidate in (("direct","edge"),("direct_proxy","edge_proxy")):
        direct=points[control]-base
        edge=points[candidate]-base
        a=direct.square().mean(axes,keepdim=True)
        b=edge.square().mean(axes,keepdim=True)
        common=(a+b)*0.5
        assert (a>1e-18).all() and (b>1e-18).all()
        for name,u,e in ((control,direct,a),(candidate,edge,b)):
            magnitude=(u*source).mean(axes,keepdim=True)/source_energy
            proposal=dict(equal_energy=u*(common/e).sqrt(),old_axis=magnitude*source,
                          orthogonal=u-magnitude*source)
            for tag,d in proposal.items():
                energy=d.square().mean(axes).reshape(-1).tolist()
                inner=(d*(y-base)).mean(axes).reshape(-1).tolist()
                scores=rows(meta,name,base+d,y,base)
                out.extend(dict(z,kind=tag,seed=seed,lead_energy=m,lead_inner=n)
                           for z,m,n in zip(scores,energy,inner))
    return out


def boundary_pairs(frame):
    result=[]
    for scope,q in (("whole",frame),("common_clock",shared_clock(frame))):
        for rate,v in [("all",q),*((str(k),z) for k,z in q.groupby("rate"))]:
            for seed,x in [(0,v),*v.groupby("seed")]:
                metrics=METRICS if scope=="whole" else ("mse",)
                f=x.groupby(["group","file","arm"])[list(metrics)].mean()
                for metric in metrics:
                    w=f[metric].unstack("arm")
                    for a in ("edge_proxy","edge_open"):
                        for b in ("direct_proxy","edge_open","edge_proxy","wide"):
                            if a!=b:
                                val=boot(w[[a,b]].dropna(),gain)
                                if val:
                                    result.append(dict(panel="forcing_extension",scope=scope,rate=rate,seed=seed,
                                                  metric=metric,arm=a,reference=b,**val))
    return pd.DataFrame(result)


@torch.no_grad()
def score(folds,idx,x):
    target=read_json(PREVIOUS/"target.json")
    p=get(PRIOR_CACHE/target["target_path"],target["target_sha256"])
    y=p["y"]
    for k in ("file","rate","origin","boundary","member"):
        assert idx[k].tolist()==[r[k] for r in p["rows"]]
    verify_clock(idx,dict(x=x,y=y))
    meta=idx[list(KEYS)].to_dict("records")
    measurements=[]
    diagnostics=[]
    for s,d in folds.items():
        for k,v in d.items():
            measurements.extend(dict(r,seed=s) for r in rows(meta,k,v,y,d["wide"]))
        diagnostics.extend(attribution(meta,d,y,s))
    raw=pd.DataFrame(measurements).assign(panel="forcing_extension")
    t=raw.groupby([*KEYS,"seed","arm"]).lead
    assert t.size().eq(20).all() and t.nunique().eq(20).all()
    raw.to_csv(RESULT/"physical_leads.csv.gz",index=False,compression=COMPRESS)
    diag=pd.DataFrame(diagnostics).assign(panel="forcing_extension")
    diag.to_csv(RESULT/"attribution.csv.gz",index=False,compression=COMPRESS)
    agg=diag.assign(segment=pd.cut(diag.lead,[0,1,5,15,20],labels=["first","2-5","6-15","16-20"]))
    stats=["mse","lead_energy","lead_inner"]
    groups=["kind","arm","segment"]
    agg=agg.groupby([*groups,"file"],observed=True)[stats].mean().groupby(level=groups,observed=True).mean()
    agg.reset_index().to_csv(RESULT/"attribution_summary.csv",index=False)
    full=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),
                    late5=raw.mse.where(raw.lead.ge(16)))
    results=paired(full)
    boundary_pairs(full).to_csv(RESULT/"boundary_paired.csv",index=False)
    results.to_csv(RESULT/"paired.csv",index=False)
    curve=raw.groupby(["rate","file","arm","lead"]).mse.mean().groupby(level=["rate","arm","lead"]).mean().reset_index()
    curve.to_csv(RESULT/"curves.csv",index=False)
    for r,v in curve.groupby("rate"):
        render(v.pivot(index="lead",columns="arm",values="mse"),dict(LABELS,direct_proxy="Free field, history query"),RESULT/f"rate{r}")
    paths=("physical_leads.csv.gz","paired.csv","attribution.csv.gz","attribution_summary.csv","curves.csv","boundary_paired.csv",
           *(p.name for p in sorted(RESULT.glob("*.png"))))
    write(RESULT/"receipt.json",dict(code=digest(Path(__file__)),issued=digest(RESULT/"issued.json"),
          freeze=digest(RESULT/"freeze.json"),target=digest(PREVIOUS/"target.json"),previously_used=True,
          products={k:digest(RESULT/k) for k in paths},physical_leads=len(raw),
          independent_confirmation_opened=0,new_native_denoises=0))
    q=results[results.scope.eq("whole")&results.rate.eq("all")&results.seed.eq(0)&results.arm.eq("edge")&
              results.reference.isin(("wide","direct","fit_clock","smoothed"))&
              results.metric.isin(("mse","first","lag1","lag4","dynamic"))]
    print(q[["metric","arm","reference","effect_pct","file_lo","file_hi"]].round(3).to_string(index=False),flush=True)


if __name__=="__main__":
    configure()
    score(*issue(freeze()))
