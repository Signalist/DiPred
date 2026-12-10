"""Compare linear readouts of learned recurrent and direct spatial features."""

from dynamic_corrector import RECEIVER_PATH, package, restore

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from context_data import CASE, fold_plan, load_groups, rng_weights
from fit_dynamic import HERE, setup
from fit_phase import GZIP, save, trusted
from kinematics_data import digest
from phase_regime_data import pool
from score_phase import pairs

OUT = HERE/"probe"
REP = ("current_energy","direct_prefix","trained_state")
PENALTY = .001


def center(x):
    return x-x.mean(2,keepdim=True)


@torch.inference_mode()
def pack_data(rows,fields,anchor,weight):
    pack = package(rows,{k:v for k,v in fields.items() if k!="y"},anchor)
    trusted(weight.parent,weight.name)
    model = restore(weight,pack)
    z,f = [],[]
    for ix in torch.arange(len(rows),device=pack.base.device).split(12):
        _,_,a,b = model(pack,ix,"state4")
        z.append(a)
        f.append(b)
    z,f = torch.cat(z),torch.cat(f)
    b = pool(pack.base)
    speed = (b/pack.scale).square().sum(1,keepdim=True).clamp_min(1e-12).sqrt()
    anomaly = (center(b)/pack.scale).square().sum(1,keepdim=True).clamp_min(1e-12).sqrt()
    lead = torch.arange(1,21,device=b.device,dtype=b.dtype)[None,None,:,None,None].expand_as(speed)/20
    common = torch.cat((f,lead,anomaly,speed),dim=1)
    prefix = torch.arange(1,21,device=b.device,dtype=b.dtype)[None,None,:,None,None]
    add = dict(current_energy=f.square(),direct_prefix=f.cumsum(2)/prefix,trained_state=z)
    features = {name:(center(torch.cat((common,v),dim=1))*pack.scale).permute(0,2,3,4,1).contiguous()
                for name,v in add.items()}
    residual = (fields["y"].to(pack.base)-pack.base)
    return features,center(pool(residual)).permute(0,2,3,4,1).contiguous(),residual


def sufficient(x,y):
    n,t,h,w,c = x.shape
    a = x.reshape(n,-1,c).double()
    b = y.reshape(n,-1,2).double()
    cross = torch.bmm(a.transpose(1,2),b)/(t*h*w)
    matrix = torch.bmm(a.transpose(1,2),a)/(t*h*w)
    return matrix.cpu().numpy(),cross.cpu().numpy()


def full_sufficient(x,error):
    g,b = [],[]
    t,h,w,c = x.shape[1:]
    size = error.shape[-2:]
    at = torch.arange(len(x),device=x.device)
    for ix in at.split(10):
        f = x[ix].permute(0,1,4,2,3).reshape(-1,c,h,w)
        v = F.interpolate(f,size=size,mode="bilinear",align_corners=False)
        a = v.reshape(len(ix),t,c,*size).permute(0,1,3,4,2)
        y = center(error[ix]).permute(0,2,3,4,1)
        power,align = sufficient(a,y)
        g.append(power)
        b.append(align)
    return np.concatenate(g),np.concatenate(b)


def readout(g,b,weights):
    a = (g*weights[:,None,None]).sum(0)/weights.sum()
    target = (b*weights[:,None,None]).sum(0)/weights.sum()
    scale = np.diag(a).clip(1e-14)**.5
    normalized = a/scale[:,None]/scale[None,:]
    w = np.linalg.solve(normalized+np.eye(len(scale))*PENALTY,target/scale[:,None])/scale[:,None]
    return w


@torch.inference_mode()
def evaluate(rows,x,y,error,w,arm):
    size = error.shape[-2:]
    material = []
    for batch in np.array_split(np.arange(len(rows)),max(1,(len(rows)+31)//32)):
        state = x[batch]
        point = state@state.new_tensor(w)
        diff = point-y[batch]
        n,t,h,k,c = point.shape
        small = point.permute(0,4,1,2,3)
        up = F.interpolate(small.transpose(1,2).reshape(n*t,c,h,k),size=size,mode="bilinear",align_corners=False)
        physical = center(up.reshape(n,t,c,*size).transpose(1,2))
        target = center(error[batch])
        risk = (physical-error[batch]).square().mean((1,2,3,4))
        dyn = (physical-target).square().mean((1,2,3,4))
        true = (2*physical*target).mean((1,2,3,4))
        power = physical.square().mean((1,2,3,4))
        raw = (error[batch].square().mean((1,2,3,4)),target.square().mean((1,2,3,4)),
               risk,dyn,diff.square().mean((1,2,3,4)),y[batch].square().mean((1,2,3,4)),true,power)
        columns = ("base_mse","base_dynamic","mse","dynamic","coarse_mse","coarse_base","alignment","energy")
        point_rows = rows.iloc[batch][CASE].copy()
        for name,array in zip(columns,raw):
            point_rows[name] = array.cpu().numpy()
        material.append(point_rows.assign(arm=arm))
    return pd.concat(material,ignore_index=True)


def scores(raw):
    out = []
    rng = np.random.default_rng(7335)
    for (phase,domain,panel,rate),d in raw.groupby(["phase","domain","panel","rate"]):
        ix = ["mse","dynamic","coarse_mse"]
        frames = {arm:q.groupby("file")[ix].mean() for arm,q in d.groupby("arm")}
        for name,a in frames.items():
            if name=="frozen_receiver":
                continue
            for ref in ("frozen_receiver","current_energy","direct_prefix"):
                if name==ref:
                    continue
                for m in ix:
                    s = pairs(a,frames[ref],m,rng)
                    if s:
                        out.append(dict(phase=phase,domain=domain,panel=panel,rate=rate,metric=m,
                                        arm=name,reference=ref,**s))
    return pd.DataFrame(out)


def run(seed,full):
    weight = HERE/f"fits_{seed}_480"/"state4"/"step480.pt"
    output = HERE/f"probe_physical_{seed}" if full else OUT if seed==42 else HERE/f"probe_{seed}"
    output.mkdir(exist_ok=True)
    (source,fields),held,fixed,identities = load_groups(with_shear=True)
    anchor = fixed["anchor"]
    x,y,e = pack_data(source,fields,anchor,weight)
    weights = rng_weights(source)/source.domain.map(fixed["fixed_risk"]).to_numpy()
    folds = fold_plan(source)
    fit,all_results = {},[]
    for arm in REP:
        g,b = full_sufficient(x[arm],e) if full else sufficient(x[arm],y)
        for fold in sorted(set(folds)):
            good = folds!=fold
            assert set(source.loc[good,"file"]).isdisjoint(source.loc[~good,"file"])
            coeff = readout(g[good],b[good],weights[good])
            p = evaluate(source.loc[~good],x[arm][~good],y[~good],e[~good],coeff,arm)
            all_results.append(p.assign(probe_fold=fold))
        fit[arm] = readout(g,b,weights)
    del x,y,e
    for rows,fields in held:
        x,y,e = pack_data(rows,fields,anchor,weight)
        for arm in REP:
            all_results.append(evaluate(rows,x[arm],y,e,fit[arm],arm).assign(probe_fold=-1))
    raw = pd.concat(all_results,ignore_index=True)
    assert np.isfinite(raw[["base_mse","mse","dynamic","coarse_mse","alignment","energy"]].to_numpy()).all()
    nul = raw[raw.arm.eq(REP[0])].assign(arm="frozen_receiver")
    for metric,result in (("mse","base_mse"),("dynamic","base_dynamic"),("coarse_mse","coarse_base")):
        nul[metric] = nul[result]
    combined = pd.concat((raw,nul),ignore_index=True)
    combined.to_csv(output/"risks.csv.gz",index=False,compression=GZIP)
    scores(combined).to_csv(output/"paired.csv",index=False)
    np.savez(output/"weights.npz",**fit)
    save(output,data=identities,code=digest(Path(__file__)),definition=digest(HERE/"STATE_PROBE.md"),
         point=digest(RECEIVER_PATH/"receipt.json"),encoder=digest(weight),penalty=PENALTY,seed=seed,objective="physical" if full else "coarse",
         no_joint_source_holdout_claim=True,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    parser.add_argument("--physical",action="store_true")
    args = parser.parse_args()
    setup()
    run(args.seed,args.physical)
