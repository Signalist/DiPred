"""Fit three disjoint complete forecast stacks and package their held-out actions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from audit_coverage import write
from block_data import endpoints
from build_relative_source import ENDPOINTS, OUT as FOLDED
from causal_transport import CausalHead, fit as fit_continuation
from context_data import SIGNED
from continuous_head import ContinuousPacket
from fit_dynamic import setup
from fit_local_transition import encode_windows, feature_map, fit_selector, risk_scales
from fit_phase import GZIP, save, training, trusted
from fit_shear_transfer import OUT as SCHEDULE, banks, features
from kinematics_data import digest
from prepare_initial_field import model_from, moments, profile
from probe_observability import optimize, score
from state_head import pack
from strict_motion import MOTION

HERE = Path(__file__).resolve().parent
OUT = HERE / "actions"
SEED = 42
STEPS = (240, 480)
BANDS = ((1, 5), (5, 15), (15, 20))
ARMS = ("signed", "shifted", "motion", "common")
KEYS = ("domain", "panel", "phase", "role", "file", "member", "origin", "rate", "stratum", "input_sha256", "target_sha256")


def replacement_draws(rows, reference, train, seed):
    bank = rows.iloc[train]
    rng = np.random.default_rng(seed)
    exact = {k: v.index.to_numpy() for k, v in bank.groupby(["domain", "panel", "rate"])}
    broad = {k: v.index.to_numpy() for k, v in bank.groupby(["domain", "rate"])}
    domain, panel, rate, file, origin = [rows[k].to_numpy() for k in ("domain", "panel", "rate", "file", "origin")]
    new, log = np.empty_like(reference), []
    for step, old in enumerate(reference):
        used = set()
        # Assign the least represented strata first so common fallback slots
        # cannot consume a rare remaining original.
        ordered = sorted(range(len(old)), key=lambda k: len(set(file[exact.get((domain[old[k]],panel[old[k]],rate[old[k]]),np.empty(0,dtype=int))])))
        for j in ordered:
            i = old[j]
            exact_pool = exact.get((domain[i],panel[i],rate[i]),np.empty(0,dtype=int))
            candidates = np.array([k for k in exact_pool if file[k] not in used])
            if not len(candidates):
                candidates = np.array([k for k in broad[(domain[i],rate[i])] if file[k] not in used])
            assert len(candidates),(step,domain[i],panel[i],used)
            distance = np.abs(origin[candidates]-origin[i])
            nearest = candidates[distance==distance.min()]
            chosen = int(rng.choice(nearest))
            new[step,j] = chosen
            used.add(file[chosen])
            log.append((step+1,j,i,chosen,domain[i],panel[i],panel[chosen],int(distance.min())))
        assert len(used)==len(old)
    assert np.isin(new,train).all() and np.array_equal(domain[new],domain[reference])
    assert np.array_equal(rate[new],rate[reference])
    names = ("step","slot","original","selected","domain","panel","selected_panel","origin_delta")
    return new,pd.DataFrame(log,columns=names)


def group_risk(rows, error, train):
    risk = error[train].square().mean((1,2,3,4)).cpu().numpy()
    return (rows.iloc[train][["domain","file"]].assign(risk=risk).groupby(["domain","file"]).risk.mean()
            .groupby(level=0).mean().to_dict())


def current_model(rows, fields, roster, anchor, fold, schedule, root, identity):
    root.mkdir(exist_ok=True)
    train = np.flatnonzero(roster==fold)
    other = np.flatnonzero(roster!=fold)
    assert set(rows.file.iloc[train]).isdisjoint(rows.file.iloc[other])
    draw, audit = replacement_draws(rows,schedule,train,55302+fold)
    audit.to_csv(root/"draws.csv.gz",index=False,compression=GZIP)
    y = fields["y"]
    dscale = group_risk(rows,y-fields[anchor],train)
    spec = root/"definition.json"
    write(spec,dict(code=digest(Path(__file__)),protocol=digest(HERE/"PROTOCOL.md"),
                    data=identity,anchor=anchor,train_fold=fold,fit_cases=len(train),
                    fitting_keys=list(rows.input_sha256.iloc[train]),fixed_scales=dscale,
                    draws=digest(root/"draws.csv.gz"),frozen_regularization="inherited archive"))
    stamp = digest(spec)
    scale = y.new_tensor(rows.domain.map(dscale).to_numpy()).cuda()
    for arm in ENDPOINTS:
        src,key=features(arm,fields,rows,anchor)
        training(root/arm,src,y.cuda(),scale,draw,key,SEED,stamp,STEPS)
    h,n = ends = endpoints(rows,fields,anchor,root)
    meta = encode_windows(rows,fields,ends,anchor)
    point = fit_selector(root/"selector",rows,meta,ends,y[train],train,dscale,stamp)
    x,_,physical = feature_map(rows,fields,ends,point,anchor)
    e = (y-point).cuda()
    first = root/"first"
    optimize(first,x,physical,e[:,:,0],risk_scales(rows,e,train),draw,SEED,"motion",stamp)
    initial = score(model_from(first,x.shape[1]),x,physical)
    shape = profile(moments(rows.iloc[train],e[train].cpu(),initial[train])).to_numpy()
    pd.DataFrame(dict(lead=range(1,21),coefficient=shape)).to_csv(root/"scalar_profile.csv",index=False)
    base = point.cuda()+initial.cuda()[:,:,None]*y.new_tensor(shape).cuda()[None,None,:,None,None]
    packet=pack(rows,fields,ends,.5)
    coord=(F.avg_pool3d(initial.cuda()[:,:,None],(1,4,4))/packet.phase.scale).asinh().expand(-1,-1,20,-1,-1)

    from dataclasses import replace
    phase=replace(packet.phase,shared=torch.cat((packet.phase.shared,coord),1))
    current=ContinuousPacket(replace(packet,phase=phase),base,None,None,(n-h).cuda())
    late=root/"continuation"
    fit_continuation(late,current,y.cuda(),scale,draw,"causal_direct",SEED,stamp)
    net=CausalHead(phase.shared.shape[1]).cuda().eval()
    net.load_state_dict(torch.load(late/"step480.pt",map_location="cpu",weights_only=True))
    with torch.inference_mode():
        pieces=[net(current,k,"causal_direct")[1].cpu() for k in torch.as_tensor(other,device="cuda").split(12)]
        action=torch.cat(pieces)
    return other,base[other].cpu(),action,current,stamp,draw,audit


def shift_support(x):
    moved=x.roll(2,dims=2)
    query=x.norm(dim=1,keepdim=True)
    current=moved.norm(dim=1,keepdim=True)
    return torch.where(current>1e-14,moved*query/current.clamp_min(1e-14),-x)


def product(a,b):
    return (a*b).flatten(start_dim=2).mean((1,2))


@torch.inference_mode()
def book(rows,fields,idx,base,d,state,fold,out_dir):
    p=state.features
    issued=fields["native"][idx].cuda()
    x=fields["x"][idx].cuda()
    action=d.cuda()
    target=fields["y"][idx].cuda()
    point=base.cuda()
    e=target-point
    ref=(x.square().mean((1,2,3,4)).clamp_min(1e-12)).sqrt()
    short=p.phase.support[SIGNED][idx].sinh()*p.phase.scale[idx]
    motion=p.phase.support[MOTION][idx].sinh()*p.phase.scale[idx]
    shift=shift_support(short)
    axis=tuple(range(1,short.ndim))
    torch.testing.assert_close(shift.norm(dim=1),short.norm(dim=1),atol=3e-7,rtol=2e-5)
    torch.testing.assert_close(short.norm(dim=1),motion.norm(dim=1),atol=3e-7,rtol=2e-5)
    move=x[:,:,-5:].diff(dim=2)
    motion_grid=F.avg_pool3d(move,(1,4,4))
    observed_scale=move.square().mean(axis).clamp_min(1e-14).sqrt()
    data=[]
    for j,(a,b) in enumerate(BANDS):
        z=action[:,:,a:b]
        residual=e[:,:,a:b]
        baseline_risk=residual.square().mean(axis)
        energy=z.square().mean(axis)
        align=(residual*z).mean(axis)
        epsilon=1e-9*ref
        denom=energy.sqrt().clamp_min(epsilon)
        times=torch.linspace(0,b-a-1,4,device=z.device).round().long()
        aligned=F.avg_pool3d(z[:,:,times],(1,4,4))
        coeff=(issued-point)[:,:,a:b]
        unit=ref*denom
        known=dict(obs_v=ref.log(),obs_move=(observed_scale/ref).log1p(),action_rms=(denom/ref).log1p(),
                   action_dynamic=(z.diff(dim=2).square().mean(axis).sqrt()/ref).log1p(),
                   base_velocity=point[:,:,a:b].square().mean(axis).sqrt()/ref,
                   native_delta=coeff.square().mean(axis).sqrt()/ref,
                   d_native=(coeff*z).mean(axis)/unit,
                   d_motion=product(aligned,motion_grid)/unit,
                   initial=(point[:,:,0]-x[:,:,-1]).square().mean((1,2,3)).sqrt()/ref)
        radial=short.norm(dim=1)
        for k in range(4):
            known[f"support_rms{k}"]=radial[:,k].square().mean((1,2)).sqrt()/ref
        for name,field in (("signed",short),("shifted",shift),("motion",motion)):
            for k in range(4):
                known[f"{name}_{k}"]=(aligned[:,:,k]*field[:,:,k]).mean((1,2,3))/unit
        frame=rows.iloc[idx][list(KEYS)].reset_index(drop=True)
        info=dict(fold=fold,band=j,energy=energy,alignment=align,base=baseline_risk,obs_scale=ref,
                  direction_target=align/unit,original_gain=2*align-energy,**known)
        data.append(frame.assign(**{k:v.detach().cpu().numpy() if torch.is_tensor(v) else v for k,v in info.items()}))
    data=pd.concat(data,ignore_index=True)
    assert np.isfinite(data.select_dtypes("number").to_numpy()).all()
    data.to_csv(out_dir/"moments.csv.gz",index=False,compression=GZIP)
    torch.save(dict(base=base.cpu(),action=d.cpu(),truth=fields["y"][idx].cpu(),
                    difference=state.raw_difference[idx].cpu(),
                    input_sha256=rows.input_sha256.iloc[idx].tolist()),out_dir/"physical_fields.pt")
    return data


def run(folds):
    _,rows,fields,_,anchor,_,identity=banks()
    trusted(FOLDED,"folds.csv.gz")
    q=pd.read_csv(FOLDED/"folds.csv.gz")
    assert rows.input_sha256.tolist()==q.input_sha256.tolist() and rows.target_sha256.tolist()==q.target_sha256.tolist()
    assert q.groupby("file").fold.nunique().eq(1).all()
    roster=q.fold.to_numpy()
    fixed=SCHEDULE/str(SEED)
    trusted(fixed,"draws.csv.gz")
    schedule=pd.read_csv(fixed/"draws.csv.gz").source_index.to_numpy().reshape(-1,8)
    OUT.mkdir(exist_ok=True)
    total=[]
    for fold in folds:
        root=OUT/str(fold)
        args=current_model(rows,fields,roster,anchor,fold,schedule,root,identity)
        idx,base,action,packet,stamp,draw,log=args
        assert not action[:,:,0].count_nonzero()
        total.append(book(rows,fields,idx,base,action,packet,fold,root))
        ids={x:digest(root/x/"receipt.json") for x in (*ENDPOINTS,"selector","first","continuation")}
        save(root,definition=stamp,fit=ids,updates=4*len(draw)+360,cross_roster=digest(FOLDED/"folds.csv.gz"),
             fallback_panel=int(log.panel.ne(log.selected_panel).sum()),core_files=int(rows.file[roster==fold].nunique()),
             new_native_denoises=0,new_confirmation_opened=0)
        print(fold,len(idx),"out-of-original issued actions",flush=True)
    pd.concat(total,ignore_index=True).to_csv(OUT/"moments.csv.gz",index=False,compression=GZIP)
    save(OUT,code=digest(Path(__file__)),folds={j:digest(OUT/str(j)/"receipt.json") for j in folds},
         updates=sum(json.loads((OUT/str(j)/"receipt.json").read_text())["updates"] for j in folds),
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folds",type=int,nargs="+",choices=(0,1,2),default=[0,1,2])
    args=p.parse_args()
    setup()
    run(args.folds)
