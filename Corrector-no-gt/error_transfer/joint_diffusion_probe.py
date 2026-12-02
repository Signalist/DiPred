"""Offline: does DiPred member identity across physical frames improve signed residual estimates?"""
import argparse
from collections import Counter
import time

import pandas as pd
import torch

from .data import Episodes, ROOT, groups
from .metrics import record
from .refinement_response import Path as Strong
from .single_diffusion import sample_seed
from .vorticity_defect import VorticityDefect
from wake_audit.evaluate import configure

WINDOWS=(20,60,160)
ARMS=("deterministic","mean","diagonal","shared","broken","joint","joint_half_a","joint_half_b")


def tile(a):
    # Each tile contains 8x8 physical grid sites. No time averaging here.
    return a.reshape(*a.shape[:-2],4,8,8,8).transpose(-3,-2).flatten(-4,-3).flatten(-2)


def untile(a):
    return a.reshape(*a.shape[:-2],4,8,8,8).transpose(-3,-2).reshape(*a.shape[:-2],32,64)


def center(a):
    return a-a.mean(2,keepdim=True)


def moments(draws):
    # [members,channel,time,tile,position] -> per-tile physical-time covariance.
    z=tile(draws-draws.mean(0,keepdim=True)).permute(1,3,2,0,4).flatten(-2)
    cov=z@z.transpose(-2,-1)/z.size(-1)
    sd=cov.diagonal(dim1=-2,dim2=-1).clamp_min(1e-14).sqrt()
    corr=cov/(sd[:,:,:,None]*sd[:,:,None,:])
    return corr,sd


def break_member_identity(draws,seed):
    g=torch.Generator().manual_seed(seed)
    index=torch.stack([torch.randperm(len(draws),generator=g) for _ in range(draws.size(2))],1).cuda()
    return draws.gather(0,index[:,None,:,None,None].expand_as(draws))


def conditional_operator(corr,sd):
    # Leave each physical frame out of its own conditioning set. Read the
    # linear conditional mean from the regularized precision matrix, then
    # restore physical units. The diagonal is exactly zero.
    eye=torch.eye(20,device=corr.device)
    inv=torch.linalg.inv(corr+.3*eye)
    weights=-inv/inv.diagonal(dim1=-2,dim2=-1).unsqueeze(-1).clamp_min(1e-6)
    return weights*(1-eye)* (sd[:,:,:,None]/sd[:,:,None,:].clamp_min(1e-7)).clamp(max=8)


def transfer(operator,signal):
    a=tile(signal).permute(0,2,1,3)
    return untile((operator@a).permute(0,2,1,3))


def remove_parallel(field,carrier):
    axes=(1,2,3)
    proj=(field*carrier).sum(axes,keepdim=True)/carrier.square().sum(axes,keepdim=True).clamp_min(1e-15)
    return field-carrier*proj


def signed_features(item,arm,shared):
    pa=item["pa"].cuda()
    gap=item["gap"].cuda()
    history=item["h"].cuda()
    defect=item["defect"].cuda()
    mean_shift=item["shift"].cuda()
    base=[pa,gap,history,defect]
    if arm!="deterministic":
        base.append(mean_shift)
    if arm not in ("deterministic","mean"):
        if arm=="diagonal":
            # Equal number of fitted gain parameters, with only the ensemble's
            # marginal scale acting on the same three signed seed fields.
            sd=item["sd"].cuda()
            norm=sd.mean(-1,keepdim=True).clamp_min(1e-7)
            mult=(sd/norm).permute(0,2,1)[:,:,:,None]
            added=[untile(tile(a)*mult) for a in (gap,history,defect)]
        else:
            s={"joint":"corr","broken":"shuffled","joint_half_a":"first","joint_half_b":"second"}.get(arm)
            corr=shared if arm=="shared" else item[s].cuda()
            operator=conditional_operator(corr,item["sd"].cuda())
            added=[transfer(operator,a) for a in (gap,history,defect)]
        for a,anchor in zip(added,(gap,history,defect)):
            # Isolate reorientation. A separate fitted direct seed already
            # permits scaling that same temporal field.
            a=a-a.mean(1,keepdim=True)
            base.append(remove_parallel(a,anchor))
    return torch.stack(base,-1)


@torch.inference_mode()
def episodes(role,member_count,repeat):
    data=Episodes("dipred",role)
    rows=data.cases(200,role,42)
    if role=="fit":
        # Two of the four source-file strata keep the diagnostic inexpensive.
        seen={}
        picked=[]
        for r in rows:
            n=seen.get(r["file"],0);seen[r["file"]]=n+1
            if n in (0,2):picked.append(r)
        rows=picked
    model=Strong()
    physics=VorticityDefect()
    items=[]
    checks=[]
    native=model.native.native
    for batch in groups(rows,4):
        seq=data.load(batch,200)
        x=seq[:,:,:20].contiguous()
        model.begin(x,200,[r["group"] for r in batch] if role=="fit" else None)
        for t in range(0,max(WINDOWS)+20,20):
            h=model.strong.h
            b,_=model.native.draw(h)
            p=model.strong.step(t,b,model.gains)[0]
            if t not in WINDOWS:continue
            physics.begin(x,"vortex")
            d=physics.fields(h,p,"vortex")[1]
            for k,r in enumerate(batch):
                normalized=((h[k:k+1]-native.mean)/native.std).expand(member_count,-1,-1,-1,-1).contiguous()
                # A single batched launch per diffusion step but K distinct
                # Gaussian trajectories. Charge K*4 network evaluations offline.
                seed=sample_seed(repeat,r["file"],r["start"],t)
                draws=native.net.rollout(normalized,seed=seed,sign=1)*native.std+native.mean
                broken=break_member_identity(draws,seed)
                if not torch.equal(draws.sort(dim=0).values,broken.sort(dim=0).values):
                    raise RuntimeError("member reassignment changed the per-site marginal samples")
                corr,sd=moments(draws)
                shuffled,other_sd=moments(broken)
                first=moments(draws[:member_count//2])[0]
                second=moments(draws[member_count//2:])[0]
                diag=torch.eye(20,device=x.device)
                offdiag=1-diag
                sa=(first*second*offdiag).sum()/((first.square()*offdiag).sum()*(second.square()*offdiag).sum()).sqrt().clamp_min(1e-12)
                checks.append(dict(role=role,file=r["file"],condition=r["re"],origin=r["start"],t=t,
                                   members=member_count,mean_gap=float((draws.mean(0)-broken.mean(0)).abs().max()),
                                   sd_gap=float((sd-other_sd).abs().max()),offdiagonal_split_cosine=float(sa),
                                   offdiagonal_shuffle_change=float(((corr-shuffled)*offdiag).square().mean().sqrt())))
                g=lambda a: (a-a.mean(1,keepdim=True)).cpu()
                target=seq[k,:,20+t:40+t]
                items.append(dict(row=r,t=t,pa=g(p[k]),gap=g(b[k]-p[k]),h=g(h[k]),defect=g(d[k]),
                                  shift=g(draws.mean(0)-b[k]),corr=corr.cpu(),sd=sd.cpu(),shuffled=shuffled.cpu(),
                                  first=first.cpu(),second=second.cpu(),target=target.cpu(),p=p[k].cpu(),
                                  scale=float(x[k].square().mean().sqrt())))
    return items,pd.DataFrame(checks)


def fit(items,shared,arm,features=signed_features):
    xx=xy=None
    counts=Counter(item["row"]["re"] for item in items)
    for entry in items:
        f=features(entry,arm,shared).flatten(1,-2)
        y=(entry["target"]-entry["p"]).cuda().flatten(1)
        norm=max(entry["scale"],1e-6)*counts[entry["row"]["re"]]
        gram=f.transpose(1,2)@f/norm
        cross=(f.transpose(1,2)@y.unsqueeze(-1))/norm
        if xx is None:
            xx=gram.double();xy=cross.double()
        else:
            xx+=gram
            xy+=cross
    diag=xx.diagonal(dim1=-2,dim2=-1)
    return torch.linalg.solve(xx+torch.diag_embed(.07*diag+.002*diag.mean(-1,keepdim=True)+1e-10),xy).squeeze(-1).float()


def probe(member_count,repeat):
    start=time.perf_counter()
    training,train_checks=episodes("fit",member_count,repeat)
    # One unconditional correlation matrix per spatial tile and velocity component.
    # All matched-window inputs for this matrix come from source files only.
    shared=torch.stack([e["corr"] for e in training]).mean(0).cuda()
    coefficients={a:fit(training,shared,a) for a in ARMS}
    fit_windows=len(training)
    print("fitted",fit_windows,"source windows",flush=True)
    source_names=sorted({e["row"]["file"] for e in training})
    del training
    dev,dev_checks=episodes("dev",member_count,repeat)
    assert not set(source_names).intersection(e["row"]["file"] for e in dev)
    out=[]
    for item in dev:
        y=item["target"].cuda()[None];p=item["p"].cuda()[None]
        for arm in ("strong",*ARMS):
            if arm=="strong":
                v=p
            else:
                f=signed_features(item,arm,shared)
                dv=torch.einsum("ctyxk,ck->ctyx",f,coefficients[arm])[None]
                v=p+center(dv)
            record(out,"single_diffusion",42,"dev",arm,[item["row"]],item["t"],v,y)
            change=v-p
            out[-1].update(shared_history=True,increment_energy=float(change.square().mean()),
                           signed_work=float((change*(y-p)).mean()),members_offline=member_count)
    suffix=f"k{member_count}_n{repeat}"
    checks=pd.concat((train_checks,dev_checks),ignore_index=True)
    if checks.mean_gap.max()>1e-6 or checks.sd_gap.max()>1e-6:
        raise ValueError("member reassignment changed a physical-time marginal")
    checks.to_csv(ROOT/"results"/f"joint_probe_identity_{suffix}.csv.gz",index=False)
    frame=pd.DataFrame(out)
    frame.to_csv(ROOT/"results/matched"/f"joint_diffusion_probe_dev_{suffix}.csv.gz",index=False)
    torch.save(dict(weights={a:w.cpu() for a,w in coefficients.items()},source_correlation=shared.cpu(),
                    source_files=source_names,draws=member_count,repeat=repeat,physical_windows=WINDOWS,
                    source_windows=fit_windows,development_windows=len(dev),
                    offline_extra_sample_network_evaluations=4*member_count*(fit_windows+len(dev)),
                    seconds=time.perf_counter()-start),ROOT/"weights"/f"joint_probe_{suffix}.pt")
    print(frame.groupby(["arm","condition","file"]).mse.mean().groupby(["arm","condition"]).mean().groupby("arm").mean().sort_values().to_string(),flush=True)
    print("offline marginal and split checks",checks[["mean_gap","sd_gap","offdiagonal_split_cosine","offdiagonal_shuffle_change"]].mean().to_dict(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--members",type=int,default=8)
    p.add_argument("--repeat",type=int,default=872)
    a=p.parse_args()
    if a.members<4 or a.members%2:p.error("an even number of at least four members is required for independent halves")
    configure("cuda")
    probe(a.members,a.repeat)
