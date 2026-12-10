"""Score real field predictions and audit moment identities for trained clocks."""
import argparse
import json

import pandas as pd
import torch

from analyze_alignment import paired,render
from clock_data import ARMS,instances,load
from fit_probe import targets
from fit_proposal import final_proposal,location
from kinematics_data import device,digest,physical
from readout_data import VALID,frozen_state
from score_calibrator import REFS,METRICS
from score_differential import trace
from score_directions import IDS,PRIOR
from shared_directions import HERE,SCOPES,valid_axes,dot as patch_dot
from train_clock import KnotReadout,use_motion_axis,use_motion_coeff,predict


def heads(path,arms):
    nets={}
    receipts={}
    for name in arms:
        file=path/f"{name}.pt"
        rec=json.loads(file.with_suffix(".json").read_text())
        assert digest(file)==rec["sha"]
        w=torch.load(file,map_location="cpu")
        m=KnotReadout(w["width"]).cuda().eval().requires_grad_(False)
        m.load_state_dict(w["weights"])
        nets[name]=m
        receipts[name]=rec["sha"]
    return nets,receipts


def summaries(data,root,scope,arms,pictures):
    keys=["role","domain","file","rate","seed","arm"]
    file=data.groupby(keys)[["mse","dynamic","mean_field","lag1","lag4","fluctuation","fluct_corr","energy","dot"]].mean()
    for name,mark in (("first",data.lead.eq(1)),("early5",data.lead.le(5)),("late5",data.lead.ge(16))):
        file[name]=data[mark].groupby(keys).mse.mean()
    p=data[["role","domain","file","group"]].copy()
    p["group"]=pd.to_numeric(p["group"],errors="raise")
    file=file.reset_index().merge(p.drop_duplicates(),on=["role","domain","file"],validate="many_to_one")
    file.to_csv(root/"files.csv.gz",index=False)
    cohorts=[("all_development",file),*list(file.groupby("domain"))]
    if scope!="all":
        cohorts.append(("held_band",file[targets(file,scope)]))
    rows=[]
    for cohort,d in cohorts:
        for arm in arms:
            for ref in ("original_proposal","frozen_center","adapt_matrix","strong_H","native","simple_refit",
                        "ordinary_logit","empirical")+tuple(k for k in arms if k!=arm):
                if ref in d.arm.unique():
                    for metric in METRICS:
                        answer=paired(d,metric,"arm",arm,ref)
                        if answer:
                            rows.append(dict(cohort=cohort,arm=arm,reference=ref,metric=metric,**answer))
    pd.DataFrame(rows).to_csv(root/"paired.csv",index=False)
    source=data[data.role.eq("sim_validation")].copy()
    mask=(source.rate.eq(1)&source.lead.mod(2).eq(0))|(source.rate.eq(2)&source.lead.le(10))
    source=source[mask]
    common=source.groupby(keys).mse.mean().reset_index()
    shared=[]
    for cohort,d in (("all_numerical",common),*list(common.groupby("domain"))):
        for arm in arms:
            for ref in ("frozen_center","original_proposal","frame","motion_both"):
                if ref!=arm and ref in d.arm.unique():
                    p=paired(d,"mse","arm",arm,ref)
                    if p:
                        shared.append(dict(cohort=cohort,arm=arm,reference=ref,**p))
    # Scope filtering requires using the raw group labels, not a filename lookup chosen by the scores.
    if scope!="all":
        d=source[targets(source,scope)].groupby(keys).mse.mean().reset_index()
        for arm in arms:
            for ref in ("frozen_center","original_proposal","frame","motion_both"):
                if ref!=arm and ref in d.arm.unique():
                    p=paired(d,"mse","arm",arm,ref)
                    if p:
                        shared.append(dict(cohort="held",arm=arm,reference=ref,**p))
    pd.DataFrame(shared).to_csv(root/"matched_times.csv",index=False)
    if scope!="all":
        data=data[targets(data,scope)]
    curves=data.groupby(keys+["lead"]).mse.mean().groupby(
         level=["role","domain","rate","seed","arm","lead"]).mean().reset_index()
    curves.to_csv(root/"curves.csv",index=False)
    if pictures:
        legend=dict(native="Native",frozen_center="Frozen strong state",original_proposal="Constant coefficient",
                    frame="Frame-based knots",motion_axis="Motion axis",motion_coeff="Motion knots",motion_both="Both motion changes")
        for (domain,rate),part in curves[curves.domain.isin(("source","numerical_cylinder"))].groupby(["domain","rate"]):
            win=part[part.arm.isin(legend)].pivot(index="lead",columns="arm",values="mse")
            assert list(win.index)==list(range(1,21))
            render(win,{k:v for k,v in legend.items() if k in win},root/f"{domain}_rate{rate}")


def overlap_rows(meta,chi,u,frame,motion):
    fine,coarse,eligible=valid_axes(u,frame)
    ff,cc,active=valid_axes(u,motion)
    eligible=eligible & active
    n=eligible.sum((1,2)).clamp_min(1)
    prod=lambda a,b:(patch_dot(a,b)*eligible).sum((1,2))/n
    shape=lambda l,r:sum((patch_dot(a,b).square()*eligible).sum((1,2))/n/2 for a in l for b in r)
    f,s=chi[::2],chi[1::2]
    rel=(2*f/s.clamp_min(1e-4)).median(2)[0].median(1)[0]
    vals=zip(meta[::2],prod(fine[1],coarse[1]).tolist(),prod(ff[1],cc[1]).tolist(),
             shape(fine,coarse).tolist(),shape(ff,cc).tolist(),rel.tolist())
    return [dict(m,frame_derivative_cos=a,motion_derivative_cos=b,frame_overlap=c,motion_overlap=d,
                 twice_fast_to_slow_motion=e) for m,a,b,c,d,e in vals]


@torch.inference_mode()
def score(scopes,seeds,arms,pictures):
    device()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    roots={(s,k):HERE/f"fit_{s}_{k}" for s in scopes for k in seeds}
    models={j:heads(path,arms) for j,path in roots.items()}
    estimates={j:[] for j in roots}
    analysis=[]
    old_state=frozen_state()
    for role in VALID:
        cached=load(role,old_state)
        keys=tuple(f"{a}_{b}" for a in ("frame","motion") for b in ("target","gram"))
        offset=0
        for records,_,h,y,scale,geom in instances(role,old_state):
            n=len(records)
            u,frame,motion,nominal,clock,x,chi=geom
            past,truth=physical(h),physical(y)
            if role=="sim_validation":
                analysis.extend(overlap_rows(records,chi,u,frame,motion))
            test={k:cached[k][offset:offset+n].cuda() for k in ("x","scale","clock")+keys}
            test["frame"]=cached["frame"].cuda()
            ids=range(n)
            offset+=n
            z=torch.zeros_like(past)
            for (scope,seed),(nets,_) in models.items():
                for arm,net in nets.items():
                    phase=clock if use_motion_coeff(arm) else nominal[None].expand(n,-1,-1,-1,-1)
                    v=motion if use_motion_axis(arm) else frame
                    coef=net(x,scale,phase)
                    q=coef[...,0,None]*u+coef[...,1,None]*v
                    excess,_,_=predict(net,test,ids,arm)
                    easy=(y-h-q).square().mean((1,2,3,4))-(y-h).square().mean((1,2,3,4))
                    torch.testing.assert_close(easy,excess,rtol=1e-3,atol=1e-8)
                    d=physical(q)
                    row=[dict(r,seed=seed) for r in records]
                    estimates[scope,seed].extend(trace(row,arm,past+d,truth,past,z,d))
                estimates[scope,seed].extend(trace([dict(r,seed=seed) for r in records],
                                                   "frozen_center",past,truth,past,z,z))
        assert offset==len(cached["meta"])
    pd.DataFrame(analysis).to_csv(HERE/"motion_orientation.csv",index=False)
    ref=pd.read_csv(PRIOR,low_memory=False)
    refs=ref[ref.arm.isin(REFS)&ref.seed.eq(42)]
    for (scope,seed),values in estimates.items():
        raw=pd.DataFrame(values)
        assert not raw.duplicated(IDS+["seed","arm","lead"]).any()
        out=roots[scope,seed]
        raw.to_csv(out/"physical_leads.csv.gz",index=False)
        comp=read_baseline(scope,seed)
        combined=pd.concat([raw,refs.assign(seed=seed),comp],ignore_index=True)
        assert not combined.duplicated(IDS+["seed","arm","lead"]).any()
        summaries(combined,out,scope,arms,pictures)
        (out/"scores.json").write_text(json.dumps(dict(scorer=digest(HERE/"score_clock.py"),
             native_calls=0,refs=digest(PRIOR),models=models[scope,seed][1],physical_rows=len(raw)),indent=2)+"\n")
        print(scope,seed,len(raw),flush=True)


def read_baseline(scope,seed):
    old=location("fit",scope,seed)
    if not (old/"physical_leads.csv.gz").is_file():
        from score_directions import HERE as original
        path=original/(f"fit_{scope}" if seed==42 else f"score_{scope}_seed{seed}")/"physical_leads.csv.gz"
        p=pd.read_csv(path)
        prior=pd.read_csv(PRIOR,usecols=IDS+["group"]).drop_duplicates()
        if "group" not in p and "group" in prior:
            p=p.merge(prior,on=IDS,validate="many_to_one")
        return p[p.center.eq("strong_state")&p.arm.eq("aligned")].assign(arm="original_proposal")
    p=pd.read_csv(old/"physical_leads.csv.gz")
    return p[p.arm.eq("original_proposal")]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scopes",nargs="+",choices=SCOPES,default=SCOPES)
    parser.add_argument("--seeds",nargs="+",choices=(42,7,109),type=int,default=(42,))
    parser.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    parser.add_argument("--skip-plots",action="store_true")
    a=parser.parse_args()
    score(a.scopes,a.seeds,a.arms,not a.skip_plots)
