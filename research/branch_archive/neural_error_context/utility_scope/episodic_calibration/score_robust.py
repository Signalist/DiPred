"""Score grouped-risk and shrinkage controls using realized physical forecasts."""
import argparse
import json

import pandas as pd
import torch

from analyze_alignment import paired, render
from fit_probe import targets
from fit_proposal import CENTER,SCOPES,SEEDS,final_proposal,location
from fit_readout import LocalReadout
from fit_robust import ARMS
from kinematics_data import device,digest,physical
from readout_data import VALID,batches,frozen_state
from score_calibrator import METRICS,REFS
from score_differential import trace
from score_directions import IDS,PRIOR
from support_data import HERE


def direct_models(folder,arms):
    models={}
    identity={}
    for a in arms:
        path=folder/f"{a}.pt"
        desc=json.loads(path.with_suffix(".json").read_text())
        assert digest(path)==desc["weight"]
        data=torch.load(path,map_location="cpu")
        net=LocalReadout(data["width"]).cuda().eval().requires_grad_(False)
        net.load_state_dict(data["weights"])
        models[a]=net
        identity[a]=desc["weight"]
    return models,identity


def summaries(raw,root,scope,pictures):
    keys=["role","domain","file","rate","seed","arm"]
    file=raw.groupby(keys)[["mse","dynamic","mean_field","lag1","lag4","fluctuation","fluct_corr","energy","dot"]].mean()
    for name,mark in (("first",raw.lead.eq(1)),("early5",raw.lead.le(5)),("late5",raw.lead.ge(16))):
        file[name]=raw[mark].groupby(keys).mse.mean()
    p=raw[["role","domain","file","group"]].copy()
    p["group"]=pd.to_numeric(p["group"],errors="raise")
    file=file.reset_index().merge(p.drop_duplicates(),on=["role","domain","file"],validate="many_to_one")
    file.to_csv(root/"files.csv.gz",index=False)
    cohorts=[("all_development",file),*list(file.groupby("domain"))]
    if scope!="all":
        cohorts.append(("held_band",file[targets(file,scope)]))
    results=[]
    for cohort,data in cohorts:
        include=set(data.arm)
        for arm in ARMS:
            for ref in [a for a in ARMS if a!=arm]+[
                "original_proposal","frozen_center","strong_H","native","simple_refit","adapt_matrix","ordinary_logit","empirical"]:
                if {arm,ref} <= include:
                    for metric in METRICS:
                        a=paired(data,metric,"arm",arm,ref)
                        if a:
                            results.append(dict(cohort=cohort,arm=arm,reference=ref,metric=metric,**a))
    pd.DataFrame(results).to_csv(root/"paired.csv",index=False)
    if scope!="all":
        raw=raw[targets(raw,scope)]
    curves=raw.groupby(keys+["lead"]).mse.mean().groupby(
        level=["role","domain","rate","seed","arm","lead"]).mean().reset_index()
    curves.to_csv(root/"curves.csv",index=False)
    if pictures:
        display=dict(native="Native",frozen_center="Frozen strong state",original_proposal="Original two-axis readout",
                     risk_mean="Mean risk",risk_robust="Grouped risk",risk_energy="Energy regularization")
        for (d,r),p in curves[curves.domain.isin(["source","numerical_cylinder"])].groupby(["domain","rate"]):
            mat=p[p.arm.isin(display)].pivot(index="lead",columns="arm",values="mse")
            assert list(mat.index)==list(range(1,21))
            render(mat,{k:v for k,v in display.items() if k in mat},root/f"{d}_rate{r}")


@torch.inference_mode()
def run(scopes,seeds,arms,pictures):
    device()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    groups=[(scope,seed,HERE/f"robust_{scope}_{seed}") for scope in scopes for seed in seeds]
    all_models={(s,k):direct_models(f,arms) for s,k,f in groups}
    physical_rows={(s,k):[] for s,k,_ in groups}
    original={}
    state=frozen_state()
    for role in VALID:
        for meta,y,scale,inputs in batches(role,state):
            h,u,axes,features=inputs[CENTER]
            h_phys,y_phys=physical(h),physical(y)
            direction=torch.stack((u,axes["aligned"]),-1)
            for s,k,folder in groups:
                if (s,k) not in original:
                    original[s,k],_=final_proposal(location("proposal",s,k),s,k,features.shape[-1])
                n=original[s,k](features,scale[:,0,...,0])
                amps={"frozen_center":torch.zeros_like(n),"original_proposal":n}
                amps.update({a:m(features,scale[:,0,...,0]) for a,m in all_models[s,k][0].items()})
                for name,c in amps.items():
                    d=physical((c[:,None,:,:,None,:]*direction).sum(-1))
                    z=torch.zeros_like(d)
                    physical_rows[s,k].extend(trace([dict(r,seed=k) for r in meta],name,h_phys+d,y_phys,h_phys,z,d))
    base=pd.read_csv(PRIOR,low_memory=False)
    base=base[base.arm.isin(REFS)&base.seed.eq(42)]
    for s,k,folder in groups:
        raw=pd.DataFrame(physical_rows[s,k])
        assert not raw.duplicated(IDS+["seed","arm","lead"]).any()
        raw.to_csv(folder/"physical_leads.csv.gz",index=False)
        summaries(pd.concat((raw,base.assign(seed=k)),ignore_index=True),folder,s,pictures)
        (folder/"scores.json").write_text(json.dumps(dict(scope=s,seed=k,scorer=digest(HERE/"score_robust.py"),
             new_native_calls=0,prior=digest(PRIOR),models=all_models[s,k][1],physical_lead_rows=len(raw)),indent=2)+"\n")
        print(s,k,len(raw),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scopes",nargs="+",choices=SCOPES,default=SCOPES)
    p.add_argument("--seeds",nargs="+",choices=SEEDS,type=int,default=(42,))
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    p.add_argument("--skip-plots",action="store_true")
    a=p.parse_args()
    run(a.scopes,a.seeds,a.arms,not a.skip_plots)
