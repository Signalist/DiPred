"""Fixed-model replay and first-lead energy controls on forcing files."""

from pathlib import Path

import pandas as pd
import torch

from analyze_alignment import render
from blend_lead_opportunity import OUT as OPP, blend
from boundary_control import model as restore_old_free
from build_issue import aux_full, short_forecasts
from decompose_leads import apply_rate, clock, terms
from episode_data import Support
from fit_cylinder_state import verify_clock
from history_basis import native_defaults
from joint_lead_model import ARMS
from kinematics_data import digest
from motion_controls import SEEDS
from objective_joint_lead import ARMS as NEW_OBJECTIVE, OUT as OBJECTIVE_DIR, restore as restore_objective
from physical_metrics import rows
from run_innovations import KEYS, read_json, write
from score_joint_lead import LABELS, paired
from score_prefix import tensor_hash
from train_joint_lead import HERE, OUT, JointPanel, restore
from train_lead_transition import Issued, restore as restore_edge
from train_prefix import COMPRESS, configure
from transfer_relative import CACHE, DEST, LOCK, PREVIOUS, PRIOR_CACHE, get

RESULT=HERE/"forcing_extension"
CANDIDATES=(*ARMS,*(a+"_boundary" for a in NEW_OBJECTIVE),"fit_scale_free")


def frozen_manifest():
    RESULT.mkdir(exist_ok=True)
    pins=read_json(DEST/"issued.json")
    assert digest(LOCK)==pins["freeze"]
    signature=dict(code=digest(Path(__file__)),opportunity=digest(OPP/"receipt.json"),
               models={str(s):digest(OUT/str(s)/"freeze.json") for s in SEEDS},
               objective={str(s):digest(OBJECTIVE_DIR/str(s)/"freeze.json") for s in SEEDS},
               prior_issue=digest(DEST/"issued.json"),prior_target=digest(PREVIOUS/"target.json"),
               checkpoint=600,previously_used=True,new_native_denoises=0,independent_confirmation_opened=0)
    path=RESULT/"freeze.json"
    if path.exists():
        assert read_json(path)==signature
    else:
        write(path,signature)
    return pins


@torch.no_grad()
def source_scale(seed,frozen,model):
    fit=JointPanel("fit",seed)
    fit.prepare(frozen)
    point=fit.issue(model,"free")
    fit.target()
    src=terms(fit.idx,fit.base,point,fit.truth,"fit_training_free",seed)
    return clock(src)


@torch.no_grad()
def issue(pins):
    archive=get(CACHE/(pins["freeze"][:20]+"-issued.pt"),pins["sha256"])
    x=archive["x"].cuda()
    idx=pd.DataFrame(archive["meta"])
    assert idx.file.nunique()==13 and len(idx)==52
    rates=x.new_tensor(idx.rate.to_numpy())
    clocks=read_json(OPP/"receipt.json")["source_fit_coefficients"]
    native_defaults()
    helper=Support()
    past=torch.cat([short_forecasts(v.contiguous(),helper) for v in x.split(8)]).cuda()
    aux=torch.cat([aux_full(v.contiguous(),helper) for v in x.split(8)]).cuda()
    folds,scales={},{}
    for seed in SEEDS:
        old=archive["prediction"][str(seed)]
        a,h,b=[old[k].cuda() for k in ("strong_native","strict_history","native")]
        f=Issued(seed)
        fresh=restore(seed)
        objective=restore_objective(seed)
        empirical=source_scale(seed,f,fresh["free"])
        scales[str(seed)]={str(r):empirical.loc[r].tolist() for r in (1,2)}
        previous_edge=restore_edge(seed,("edge_proxy",))["edge_proxy"]
        previous_free=restore_old_free(seed,"direct_proxy")
        methods=dict(old_edge=(previous_edge,"edge_proxy"),old_free=(previous_free,"direct_proxy"))
        methods.update({k:(v,k) for k,v in fresh.items()})
        methods.update({k+"_boundary":(v,k) for k,v in objective.items()})
        predictions={k:[] for k in (*methods,"wide")}
        for j in range(0,len(x),8):
            s=slice(j,j+8)
            u=f.readout(x[s],a[s],h[s],b[s],aux[s],rates[s],past[s])
            predictions["wide"].append(u["base"])
            for k,(m,arm) in methods.items():
                predictions[k].append(m(u["proxy"],u["tokens"],u["base"],u["history"],arm)[0])
        d={k:torch.cat(v).cpu() for k,v in predictions.items()}
        d["fit_blend"]=blend(clocks[str(seed)],idx,d["old_free"],d["old_edge"])
        d["fit_scale_free"]=apply_rate(empirical,idx,d["wide"],d["free"])
        for k in ("native","simple_refit","strong_native","free_convex"):
            d[k]=old[k]
        folds[seed]=d
    write(RESULT/"issued.json",dict(freeze=digest(RESULT/"freeze.json"),files=int(idx.file.nunique()),
          windows=len(idx),forecast_sha256={str(s):{k:tensor_hash(k,v) for k,v in f.items()} for s,f in folds.items()},
          source_fit_scales=scales,new_native_denoises=0,independent_confirmation_opened=0))
    return folds,idx,x.cpu()


def equal_energy(points,y,meta,seed):
    base=points["wide"]
    ax=(1,3,4)
    report=[]
    for arm in NEW_OBJECTIVE:
        a=points[arm]-base
        b=points[arm+"_boundary"]-base
        na=a.square().mean(ax,keepdim=True)
        nb=b.square().mean(ax,keepdim=True)
        assert (na>1e-18).all() and (nb>1e-18).all()
        target=(na+nb)*.5
        for label,d,n in ((arm,a,na),(arm+"_boundary",b,nb)):
            matched=d*(target/n).sqrt()
            energy=matched.square().mean(ax).reshape(-1).tolist()
            alignment=(matched*(y-base)).mean(ax).reshape(-1).tolist()
            r=rows(meta,label,base+matched,y,base)
            report.extend(dict(v,seed=seed,lead_energy=e,lead_inner=p) for v,e,p in zip(r,energy,alignment))
    return report


@torch.no_grad()
def score(folds,idx,x):
    target=read_json(PREVIOUS/"target.json")
    data=get(PRIOR_CACHE/target["target_path"],target["target_sha256"])
    y=data["y"]
    for k in ("file","rate","origin","boundary","member"):
        assert idx[k].tolist()==[r[k] for r in data["rows"]]
    verify_clock(idx,dict(x=x,y=y))
    meta=idx[list(KEYS)].to_dict("records")
    raw=pd.DataFrame([dict(r,seed=s) for s,t in folds.items() for k,v in t.items()
                      for r in rows(meta,k,v,y,t["wide"])]).assign(panel="forcing_extension")
    assert raw.groupby([*KEYS,"seed","arm"]).lead.size().eq(20).all()
    raw.to_csv(RESULT/"physical_leads.csv.gz",index=False,compression=COMPRESS)
    prev=HERE.parent/"lead_transition/forcing_extension"
    identity=read_json(prev/"receipt.json")
    old_path=prev/"physical_leads.csv.gz"
    assert digest(old_path)==identity["products"][old_path.name]
    old=pd.read_csv(old_path)
    keys=[*KEYS,"seed","lead"]
    for k,n in (("old_free","direct_proxy"),("old_edge","edge_proxy"),("wide","wide")):
        measured=raw[raw.arm.eq(k)].set_index(keys).mse.sort_index()
        frozen=old[old.arm.eq(n)].set_index(keys).mse.reindex(measured.index)
        assert frozen.notna().all() and (measured-frozen).abs().max()<1e-7
    diagnostics=pd.DataFrame([v for s,t in folds.items() for v in equal_energy(t,y,meta,s)])
    diagnostics.to_csv(RESULT/"equal_energy.csv.gz",index=False,compression=COMPRESS)
    eq=diagnostics.assign(segment=pd.cut(diagnostics.lead,[0,1,5,15,20],labels=["first","2-5","6-15","16-20"]))
    grouped=eq.groupby(["arm","segment","file"],observed=True)[["mse","lead_energy","lead_inner"]].mean()
    grouped.groupby(level=["arm","segment"],observed=True).mean().to_csv(RESULT/"equal_energy_summary.csv")
    t=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),
                 late5=raw.mse.where(raw.lead.ge(16)))
    paired_result=paired(t,CANDIDATES)
    paired_result.to_csv(RESULT/"paired.csv",index=False)
    c=raw.groupby(["rate","file","arm","lead"]).mse.mean().groupby(level=["rate","arm","lead"]).mean().reset_index()
    c.to_csv(RESULT/"curves.csv",index=False)
    for r,g in c.groupby("rate"):
        names=dict(LABELS,fit_scale_free="Source-fitted scale of free correction")
        render(g.pivot(index="lead",columns="arm",values="mse"),names,RESULT/f"rate{r}")
    files=("physical_leads.csv.gz","paired.csv","curves.csv","equal_energy.csv.gz","equal_energy_summary.csv",
           *(p.name for p in sorted(RESULT.glob("*.png"))))
    write(RESULT/"receipt.json",dict(code=digest(Path(__file__)),freeze=digest(RESULT/"freeze.json"),
          issue=digest(RESULT/"issued.json"),target=digest(PREVIOUS/"target.json"),independent_confirmation_opened=0,
          products={k:digest(RESULT/k) for k in files},physical_leads=len(raw),new_native_denoises=0,previously_used=True))
    q=paired_result[paired_result.seed.eq(0)&paired_result.rate.eq("all")&paired_result.scope.eq("whole")&
                    paired_result.arm.isin(("free_boundary","joint_boundary","fit_scale_free"))&
                    paired_result.reference.isin(("free","joint","old_free","fit_blend","fit_scale_free","wide"))&
                    paired_result.metric.isin(("mse","first"))]
    print(q[["arm","metric","reference","effect_pct","file_lo","file_hi"]].round(3).to_string(index=False),flush=True)


if __name__=="__main__":
    configure()
    score(*issue(frozen_manifest()))
