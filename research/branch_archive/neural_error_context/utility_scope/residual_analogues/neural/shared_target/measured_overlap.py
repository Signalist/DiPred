"""Contrast overlap-induced correlations with utility from a legal single-issued residual."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired, render
from fit_material import set_device
from issue_measured import restore
from kinematics_data import digest
from learned_basis import field_from, tiles
from measured_attention import ANCHOR, ARMS, HEAD, OUT as MODELS, available
from physical_metrics import rows
from projected_phase import short_issues
from episode_data import Support
from revision_data import load_roles
from revision_refs import compare_simple

HERE=Path(__file__).resolve().parent
OUT=HERE/"records"
ROLES=("fit","source_selection")
SHIFTS=(4,8)
USED=(ANCHOR,"native","strong_state_history","ordinary_logit","prior_final","empirical","fforma6")
IDENT=("role","domain","file","rate","member","origin","shift")
PROBE=("aligned_current","aligned_earlier","wrong_file","wrong_space","motion_current","mispaired_current",
       "same_weight_current_raw","frozen_simple")


def dot(a,b):
    return (a*b).mean((1,2,3,4))


def cosine(a,b):
    return dot(a,b)/(dot(a,a)*dot(b,b)).clamp_min(1e-25).sqrt()


def unit(v):
    n=v.square().sum((3,5,6),keepdim=True).sqrt()
    return v/n.clamp_min(1e-12),n


def project(v,direction):
    return v-(v*direction).sum((3,5,6),keepdim=True)*direction


@torch.inference_mode()
def issued(data,index):
    truth=data["y"]
    p={k:v for k,v in data.items() if k!="y"}
    assert p["x"].shape[0]==138
    compare_simple(p)
    p["support"]=short_issues(p["x"],Support())
    def pieces(model,d,arm):
        f=available(d,arm)
        return torch.cat([model(*(v[n:n+12] for v in f),arm)[0] for n in range(0,len(index),12)])
    weights={}
    fields={k:p[k] for k in USED}
    for a in ARMS:
        engine=restore(a,MODELS/"42",720)
        delta=pieces(engine,p,a)
        fields[a]=p[ANCHOR]+delta
        weights[a]=digest(MODELS/"42"/f"{a}_720.pt")
    return fields,truth,weights


def complete(meta,p,y):
    score=[]
    for k,r in p.items():
        score.extend(rows(meta,k,r,y,p[ANCHOR]))
    f=pd.DataFrame(score)
    assert len(f)==138*20*len(p)
    assert not f.duplicated([*IDENT,"arm","lead"]).any()
    f.to_csv(OUT/"ordinary_physical_leads.csv.gz",index=False)
    grouped=f.groupby(["role","domain","file","rate","arm"]).mse.mean().reset_index()
    comparisons=[]
    for role,g in grouped.groupby("role"):
        for k in sorted(set(g.arm)-{HEAD}):
            stats=paired(g[g.arm.isin((HEAD,k))],"mse","arm",HEAD,k)
            comparisons.append(dict(role=role,arm=HEAD,reference=k,**stats))
    pd.DataFrame(comparisons).to_csv(OUT/"ordinary_physical_paired.csv",index=False)
    curve=f.groupby(["role","file","arm","lead"]).mse.mean().groupby(level=["role","arm","lead"]).mean().reset_index()
    curve.to_csv(OUT/"ordinary_curves.csv",index=False)
    display=dict(native="Native DiPred",simple_refit="SimpleRes",signed_native="Aligned signed state",
                 signed_history="History query",motion_native="Matched motion",mispaired_native="Mispaired support",
                 signed_parallel="Matched parallel")
    for role,g in curve.groupby("role"):
        render(g.pivot(index="lead",columns="arm",values="mse"),display,OUT/f"{role}_complete")


def place(index,file_rows,earlier,later,role,shift):
    lookup=index.iloc[later].reset_index(drop=True)
    assert lookup.role.eq(role).all() and lookup.file.is_unique
    same=index.iloc[earlier].reset_index(drop=True)
    assert lookup.file.equals(same.file) and same["shift"].eq(0).all() and lookup["shift"].eq(shift).all()
    assert (lookup.origin-same.origin).eq(shift).all()
    assert len(lookup)==len(file_rows)
    return lookup


def paired_diagnostic(fields,y,index):
    stats,records=[],[]
    resid_check,same_positions=0.,0
    for role,g in index.groupby("role",sort=False):
        table=g.pivot(index="file",columns="shift",values="row")
        for shift in SHIFTS:
            ids0,ids1=(table[k].to_numpy(dtype=np.int64) for k in (0,shift))
            meta=place(index,table,ids0,ids1,role,shift)
            T=20-shift
            truth=y[ids1,:,:T]
            assert torch.equal(y[ids0,:,shift:],truth)
            same_positions+=len(truth)*T
            p0,p1=fields[ANCHOR][ids0,:,shift:],fields[ANCHOR][ids1,:,:T]
            e0,e1=truth-p0,truth-p1
            revise=p1-p0
            q,_=unit(tiles(revise))
            c0,c1=(project(tiles(e),q) for e in (e0,e1))
            difference=float((c0-c1).abs().max())
            resid_check=max(resid_check,difference)
            assert difference<2e-6
            clean=field_from(c1)
            d_old=fields[HEAD][ids0,:,shift:]-p0
            d_cur=fields[HEAD][ids1,:,:T]-p1
            support={
                "aligned_current":d_cur,
                "aligned_earlier":d_old,
                "wrong_file":d_cur.roll(1,dims=0),
                "wrong_space":d_cur.roll((8,16),dims=(-2,-1)),
                "motion_current":fields["motion_native"][ids1,:,:T]-p1,
                "mispaired_current":fields["mispaired_native"][ids1,:,:T]-p1,
            }
            donor=meta.file.roll(1) if hasattr(meta.file,"roll") else pd.Series(np.roll(meta.file.to_numpy(),1))
            assert (donor.to_numpy()!=meta.file.to_numpy()).all()
            projected={k:project(tiles(v),q) for k,v in support.items()}
            normal={k:unit(x) for k,x in projected.items()}
            common=normal["aligned_current"][1]*torch.stack([n.gt(1e-12) for _,n in normal.values()]).all(0)
            options={name:field_from(vector*common) for name,(vector,_) in normal.items()}
            options.update(same_weight_current_raw=d_cur,frozen_simple=torch.zeros_like(d_cur))
            risk0=dot(e0,e0)
            risk1=dot(e1,e1)
            base_values=torch.stack((cosine(e0,e1),cosine(d_old,d_cur),risk0,risk1,dot(revise,revise),
                                     dot(clean,clean),dot(clean,clean)/risk1.clamp_min(1e-15)),dim=-1)
            names=["truth_shared_residual_cosine","independent_issue_increment_cosine","earlier_mse","later_mse",
                   "revision_energy","common_perpendicular_residual_mse","fraction_residual_perpendicular"]
            frame=pd.concat((meta[list(IDENT)],pd.DataFrame(base_values.cpu().numpy(),columns=names)),axis=1)
            frame["wrong_file"]=donor.to_numpy()
            stats.append(frame)
            for label,d in options.items():
                # Projection is orthogonal to the change in the SimpleRes point.
                err=e1-d
                dot_true=dot(e1,d)
                power=dot(d,d)
                mse=dot(err,err)
                assert torch.allclose(mse,risk1+power-2*dot_true,rtol=2e-5,atol=2e-9)
                dat=torch.stack((mse,risk1,dot_true,power,dot(clean,d),cosine(clean,d)),dim=-1)
                measurements=["mse","simple_mse","dot","energy","perpendicular_dot","perpendicular_cosine"]
                res=pd.concat((meta[list(IDENT)],pd.DataFrame(dat.cpu().numpy(),columns=measurements)),axis=1)
                records.append(res.assign(arm=label))
    return pd.concat(stats,ignore_index=True),pd.concat(records,ignore_index=True),same_positions,resid_check


def report(basics,data):
    basics.to_csv(OUT/"same_target_pairs.csv",index=False)
    k=["role","shift"]
    basic_metrics=["truth_shared_residual_cosine","independent_issue_increment_cosine","earlier_mse","later_mse",
                   "revision_energy","common_perpendicular_residual_mse","fraction_residual_perpendicular"]
    basics.groupby(k)[basic_metrics].mean().to_csv(OUT/"same_target_summary.csv")
    data.to_csv(OUT/"utility_windows.csv",index=False)
    comparison=[]
    for (role,shift),g in data.groupby(k):
        for arm in ("aligned_current","same_weight_current_raw"):
            for ref in sorted(set(g.arm)-{arm}):
                z=g[g.arm.isin((arm,ref))]
                stat=paired(z,"mse","arm",arm,ref)
                means=z.groupby("arm")["mse"].mean()
                comparison.append(dict(role=role,shift=shift,arm=arm,reference=ref,absolute=means[arm],
                                       reference_absolute=means[ref],**stat))
    pd.DataFrame(comparison).to_csv(OUT/"utility_paired.csv",index=False)
    equal=data[data.arm.isin(PROBE[:6])].pivot(index=list(IDENT),columns="arm",values="energy")
    discrepancy=(equal.max(axis=1)-equal.min(axis=1))/equal.max(axis=1).clip(lower=1e-12)
    assert discrepancy.max()<2e-6
    return float(discrepancy.max())


@torch.inference_mode()
def main():
    set_device()
    OUT.mkdir(exist_ok=True)
    p,index,source=load_roles(ROLES,["x","y",*USED])
    index=index.assign(row=np.arange(len(index)))
    assert index.groupby("role").file.nunique().to_dict()=={"fit":31,"source_selection":15}
    assert set(index[index.role.eq("fit")].file).isdisjoint(index[index.role.eq("source_selection")].file)
    pred,y,weights=issued(p,index)
    complete(index[list(IDENT)].to_dict("records"),pred,y)
    basics,u,positions,m=paired_diagnostic(pred,y,index)
    assert len(basics)==46*2 and len(u)==len(basics)*len(PROBE) and positions==46*(16+12)
    tol=report(basics,u)
    rec=dict(code=digest(Path(__file__)),sources=source,frozen_weights=weights,original_files=46,issued_windows=138,
             equal_physical_target_positions=positions,target_identity_max_absolute_float_error=m,
             shared_power_max_relative_error=tol,examples_training_for_this_experiment=0,
             native_calls_for_this_experiment=0,confirmation_files_opened=0)
    (OUT/"receipt.json").write_text(json.dumps(rec,indent=2)+"\n")
    print("Verified",positions,"repeated physical target times on",len(basics),"original-file shift pairs.",flush=True)


if __name__=="__main__":
    main()
