"""Frozen comparisons with the fitted blend and matched precision controls."""

import argparse
from pathlib import Path

import pandas as pd
import torch

from analyze_alignment import render
from blend_lead_opportunity import OUT as OPPORTUNITY
from kinematics_data import digest
from joint_lead_model import ARMS
from motion_controls import SEEDS
from objective_joint_lead import ARMS as OBJECTIVE, OUT as OBJECTIVE_DIR, restore as restore_objective
from physical_metrics import rows
from run_innovations import KEYS, read_json, write
from sampling_context.score_context import METRICS, boot, gain
from score_innovations import shared_clock
from score_prefix import tensor_hash
from train_joint_lead import HERE, OUT, JointPanel, restore
from train_lead_transition import HERE as PREVIOUS, Issued
from train_prefix import COMPRESS, configure

COMPETITORS=("wide","old_free","old_edge","fit_blend","native","simple_refit","strong_native",
             "free_convex","wide_history")
LABELS=dict(native="Native",simple_refit="SimpleRes",wide="Frozen wide",old_free="Frozen free",
            old_edge="Frozen increments",fit_blend="Source-fitted blend",free="Learned free",
            clock="Lead-only precision",shifted="Displaced precision",joint="Local precision",
            free_boundary="Free plus first-lead loss",joint_boundary="Local precision plus first-lead loss")


def paired(frame,candidates):
    result=[]
    for panel,t in frame.groupby("panel"):
        for scope,h in (("whole",t),("common_clock",shared_clock(t))):
            for rate,q in [("all",h),*((str(k),z) for k,z in h.groupby("rate"))]:
                for seed,a in [(0,q),*q.groupby("seed")]:
                    metrics=METRICS if scope=="whole" else ("mse",)
                    f=a.groupby(["group","file","arm"])[list(metrics)].mean()
                    for metric in metrics:
                        w=f[metric].unstack("arm")
                        for arm in candidates:
                            if arm not in w:
                                continue
                            for ref in (*COMPETITORS,*candidates):
                                if ref==arm or ref not in w:
                                    continue
                                d=w[[arm,ref]].dropna()
                                score=boot(d,gain)
                                if score:
                                    result.append(dict(panel=panel,scope=scope,rate=rate,seed=seed,metric=metric,arm=arm,
                                             reference=ref,improved_files=int(d[arm].lt(d[ref]).sum()),**score))
    return pd.DataFrame(result)


@torch.no_grad()
def issue(p,model,arm,labels):
    acc,precisions=[],[]
    for start in range(0,len(p.x),8):
        s=slice(start,start+8)
        out,_,weight=p.predict(model,arm,s)
        acc.append(out)
        stats=(weight.mean((1,3,4)),weight.var((1,3,4),unbiased=False),
               weight.amin((1,3,4)),weight.amax((1,3,4)))
        buffer=torch.stack(stats,dim=-1).cpu().numpy()
        keys=p.idx.iloc[s][list(KEYS)]
        for j in range(20):
            data=buffer[:,j]
            precisions.append(keys.assign(arm=labels,lead=j+1,weight=data[:,0],spatial_variance=data[:,1],
                                          spatial_min=data[:,2],spatial_max=data[:,3]))
    return torch.cat(acc),pd.concat(precisions,ignore_index=True)


def refs():
    opp=read_json(OPPORTUNITY/"receipt.json")
    p=OPPORTUNITY/"physical_leads.csv.gz"
    assert digest(p)==opp["products"][p.name]
    forecast=pd.read_csv(p)
    forecast=forecast[forecast.arm.isin(COMPETITORS)]
    q=PREVIOUS/"results/physical_leads.csv.gz"
    prior=read_json(q.parent/"receipt.json")
    assert digest(q)==prior["products"][q.name]
    original=pd.read_csv(q)
    return pd.concat([forecast,original[original.arm.isin(COMPETITORS[-5:])]],ignore_index=True)


@torch.no_grad()
def run(seeds,replay,objective):
    configure()
    dest=HERE/("results" if replay else "screen")
    dest.mkdir(exist_ok=True)
    candidates=(*ARMS,*(a+"_boundary" for a in OBJECTIVE)) if objective else ARMS
    references=refs()
    pins,physical,precision={},{},[]
    diagnostics=[]
    for seed in seeds:
        bundle=Issued(seed)
        chosen={k:(k,v) for k,v in restore(seed).items()}
        if objective:
            chosen.update({k+"_boundary":(k,v) for k,v in restore_objective(seed).items()})
        for name in ("source_held","registered_replay") if replay else ("source_held",):
            p=JointPanel(name,seed)
            p.prepare(bundle)
            forecasts={}
            for label,(arm,m) in chosen.items():
                v,q=issue(p,m,arm,label)
                forecasts[label]=v
                precision.append(q.assign(seed=seed))
            state=chosen["joint"][1]
            displaced=p.issue(state,"shifted")
            hook=state.log_weight.register_forward_hook(
                lambda layer,inp,o:o.mean((-2,-1),keepdim=True).expand_as(o))
            try:
                flat=p.issue(state,"joint")
            finally:
                hook.remove()
            pins[f"{seed}/{name}"]={k:tensor_hash(k,v) for k,v in forecasts.items()}
            p.target()
            f=pd.DataFrame([dict(r,seed=seed) for k,v in forecasts.items()
                            for r in rows(p.meta,k,v,p.truth,p.base)])
            old=references[references.seed.eq(seed)&references.panel.eq(name)]
            physical[seed,name]=pd.concat((f,old),ignore_index=True)
            diagnostics.extend(dict(z,seed=seed) for k,v in (("joint",forecasts["joint"]),("same_weights_shifted",displaced),
                              ("same_weights_flat",flat)) for z in rows(p.meta,k,v,p.truth,p.base))
    t=pd.concat(list(physical.values()),ignore_index=True)
    tests=t.groupby([*KEYS,"seed","arm"]).lead
    assert tests.size().eq(20).all() and tests.nunique().eq(20).all()
    t.to_csv(dest/"physical_leads.csv.gz",index=False,compression=COMPRESS)
    pd.concat(precision,ignore_index=True).to_csv(dest/"weights.csv.gz",index=False,compression=COMPRESS)
    pd.DataFrame(diagnostics).to_csv(dest/"gate_swap.csv.gz",index=False,compression=COMPRESS)
    full=t.assign(first=t.mse.where(t.lead.eq(1)),early5=t.mse.where(t.lead.le(5)),
                  late5=t.mse.where(t.lead.ge(16)))
    q=paired(full,candidates)
    q.to_csv(dest/"paired.csv",index=False)
    curve=t.groupby(["panel","rate","file","arm","lead"]).mse.mean()
    curve=curve.groupby(level=["panel","rate","arm","lead"]).mean().reset_index()
    curve.to_csv(dest/"curves.csv",index=False)
    for (panel,rate),d in curve.groupby(["panel","rate"]):
        labels={k:v for k,v in LABELS.items() if k in d.arm.unique()}
        render(d.pivot(index="lead",columns="arm",values="mse"),labels,dest/f"{panel}_rate{rate}")
    write(dest/"receipt.json",dict(code=digest(Path(__file__)),blend=digest(OPPORTUNITY/"receipt.json"),
          uniform={str(s):digest(OUT/str(s)/"freeze.json") for s in seeds},
          boundary={str(s):digest(OBJECTIVE_DIR/str(s)/"freeze.json") for s in seeds} if objective else {},
          observed_only_sha256=pins,physical_leads=len(t),new_native_denoises=0,
          products={p.name:digest(p) for p in dest.iterdir() if p.name!="receipt.json"},
          independent_confirmation_opened=0))
    subset=q[q.seed.eq(0)&q.rate.eq("all")&q.scope.eq("whole")&q.metric.isin(("mse","first"))&
             q.arm.isin(("joint","joint_boundary","free_boundary"))&q.reference.isin(("old_free","old_edge","fit_blend","free","clock","shifted","joint"))]
    print(subset[["panel","arm","metric","reference","effect_pct","file_lo","file_hi"]].round(3).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=[42])
    p.add_argument("--replay",action="store_true")
    p.add_argument("--objective",action="store_true")
    a=p.parse_args()
    run(a.seeds,a.replay,a.objective)
