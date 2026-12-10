"""Run the complete physical forecast for the horizon-response controls."""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired,render
from calibrator import strip_context
from fit_probe import targets
from fit_proposal import CENTER,SCOPES,SEEDS,final_proposal,location
from horizon_data import horizon_cache
from horizon_model import ARMS,HorizonResponse
from kinematics_data import device,digest,physical
from readout_data import VALID,batches,frozen_state
from score_calibrator import METRICS,REFS
from score_differential import trace
from score_directions import IDS,PRIOR
from support_data import HERE


def heads(folder,arms):
    nets={}
    receipts={}
    for arm in arms:
        file=folder/f"{arm}.pt"
        desc=json.loads(file.with_suffix(".json").read_text())
        assert desc["sha"]==digest(file)
        d=torch.load(file,map_location="cpu")
        n=HorizonResponse(d["width"]).cuda().eval().requires_grad_(False)
        n.load_state_dict(d["state"])
        nets[arm]=n
        receipts[arm]=desc["sha"]
    return nets,receipts


def report(frame,folder,scope,plot):
    key=["role","domain","file","rate","seed","arm"]
    groups=frame.groupby(key)
    file=groups[["mse","dynamic","mean_field","lag1","lag4","fluctuation",
                 "fluct_corr","energy","dot"]].mean()
    for n,mark in [("first",frame.lead.eq(1)),("early5",frame.lead.le(5)),("late5",frame.lead.ge(16))]:
        file[n]=frame[mark].groupby(key).mse.mean()
    p=frame[["role","domain","file","group"]].copy()
    p["group"]=pd.to_numeric(p["group"],errors="raise")
    file=file.reset_index().merge(p.drop_duplicates(),on=["role","domain","file"],validate="many_to_one")
    file.to_csv(folder/"files.csv.gz",index=False)
    summary=[]
    cohorts=[("all_development",file)]+list(file.groupby("domain"))
    if scope!="all":
        cohorts.append(("held_band",file[targets(file,scope)]))
    for cohort,table in cohorts:
        valid=set(table.arm)
        for arm in ARMS:
            for ref in tuple(a for a in ARMS if a!=arm)+("frozen_center","original_proposal","native",
                    "simple_refit","strong_direct","strong_H","ordinary_logit","empirical","adapt_matrix"):
                if {arm,ref}<=valid:
                    for metric in METRICS:
                        a=paired(table,metric,"arm",arm,ref)
                        if a:
                            summary.append(dict(cohort=cohort,arm=arm,reference=ref,metric=metric,**a))
    pd.DataFrame(summary).to_csv(folder/"paired.csv",index=False)
    marked=frame[targets(frame,scope)] if scope!="all" else frame
    if scope!="all":
        marked.to_csv(folder/"held_band_leads.csv.gz",index=False)
    for name,source in (("all",frame),("evaluate",marked)):
        d=source.groupby(key+["lead"]).mse.mean().groupby(
            level=["role","domain","rate","seed","arm","lead"]).mean().reset_index()
        d.to_csv(folder/f"curves_{name}.csv",index=False)
        if name=="evaluate" and plot:
            kinds=("numerical_cylinder","source") if scope=="all" else ("numerical_cylinder",)
            display=dict(native="Native",frozen_center="Frozen strong state",original_proposal="Uncalibrated direction",
                         long_aligned="Long paired episodes",long_misplaced="Displaced errors",
                         long_activity="Activity only")
            for (domain,rate),rows in d[d.domain.isin(kinds)].groupby(["domain","rate"]):
                m=rows[rows.arm.isin(display)].pivot(index="lead",columns="arm",values="mse")
                assert list(m.index)==list(range(1,21))
                render(m,{k:v for k,v in display.items() if k in m},folder/f"{domain}_rate{rate}")


@torch.inference_mode()
def run(scope,seed,arms,plot):
    device()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    root=HERE/f"horizon_{scope}_{seed}"
    models,receipts=heads(root,arms)
    stage1=None
    base=frozen_state()
    saved=[]
    diagnostics=[]
    for role in VALID:
        ctx=horizon_cache(role)
        offset=0
        for meta,y,scale,p in batches(role,base):
            assert ctx["meta"][offset:offset+len(meta)]==meta
            h,u,axes,f=p[CENTER]
            ref=physical(h)
            target=physical(y)
            direc=torch.stack((u,axes["aligned"]),-1)
            vals={k:ctx[k][offset:offset+len(meta)].cuda() for k in ("key","aligned","misplaced")}
            offset+=len(meta)
            if stage1 is None:
                stage1,_=final_proposal(location("proposal",scope,seed),scope,seed,f.shape[-1])
            amp=stage1(f,scale[:,0,...,0])
            terms={"frozen_center":torch.zeros_like(amp),"original_proposal":amp}
            x=strip_context(f)
            for arm,net in models.items():
                c,w,m=net(x,scale[:,0,...,0],vals["key"],vals["aligned"],vals["misplaced"],arm)
                terms[arm]=c
                for a,b,d,r in zip(c.abs().mean((1,2)).tolist(),w.mean((1,2)).tolist(),
                                   m.abs().mean((1,2)).tolist(),meta):
                    diagnostics.append(dict(r,seed=seed,arm=arm,coef_native=a[0],coef_derivative=a[1],
                                            attention=tuple(b),response=tuple(d)))
            z=torch.zeros_like(ref)
            for arm,coef in terms.items():
                delta=physical((coef[:,None,:,:,None,:]*direc).sum(-1))
                saved.extend(trace([dict(r,seed=seed) for r in meta],arm,ref+delta,target,ref,z,delta))
        assert offset==len(ctx["meta"])
    raw=pd.DataFrame(saved)
    assert not raw.duplicated(IDS+["seed","arm","lead"]).any()
    raw.to_csv(root/"physical_leads.csv.gz",index=False)
    pd.DataFrame(diagnostics).to_csv(root/"responses.csv.gz",index=False)
    prior=pd.read_csv(PRIOR,low_memory=False)
    ref=prior[prior.arm.isin(REFS)&prior.seed.eq(42)].assign(seed=seed)
    report(pd.concat((raw,ref),ignore_index=True),root,scope,plot)
    (root/"scores.json").write_text(json.dumps(dict(scope=scope,seed=seed,new_native_calls=0,
        prior=digest(PRIOR),scorer=digest(HERE/"score_horizon.py"),models=receipts,
        physical_rows=len(raw)),indent=2)+"\n")
    print(scope,seed,len(raw),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scopes",nargs="+",choices=SCOPES,default=SCOPES)
    p.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=(42,))
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    p.add_argument("--skip-plots",action="store_true")
    a=p.parse_args()
    for scope in a.scopes:
        for seed in a.seeds:
            run(scope,seed,a.arms,not a.skip_plots)
