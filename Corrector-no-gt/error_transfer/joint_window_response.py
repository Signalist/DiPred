"""Offline paired-trajectory responses across a published strong-Corrector window boundary."""
import argparse
import time

import pandas as pd
import torch

from .data import Episodes, ROOT, groups
from .joint_diffusion_probe import WINDOWS, center, fit, remove_parallel, tile, transfer
from .metrics import record
from .refinement_response import Path as Strong
from .single_diffusion import sample_seed
from .vorticity_defect import VorticityDefect
from wake_audit.evaluate import configure

ARMS=("direct","diagonal","source","broken","paired","half_a","half_b")


def anomalies(draws):
    z=tile(draws-draws.mean(0,keepdim=True)).permute(1,3,2,0,4).flatten(-2)
    sd=z.square().mean(-1).clamp_min(1e-16).sqrt()
    return z/sd.unsqueeze(-1),sd


def relation(past,future):
    first,s1=anomalies(past)
    last,s2=anomalies(future)
    n=first.size(-1)
    c11=first@first.transpose(-1,-2)/n
    c21=last@first.transpose(-1,-2)/n
    return c11,c21,s1,s2


def operator(c11,c21,s1,s2):
    eye=torch.eye(c11.size(-1),device=c11.device)
    # Regression of the child trajectory on the preceding published trajectory.
    normal=c11+.35*eye
    return torch.linalg.solve(normal,c21.transpose(-1,-2)).transpose(-1,-2)*(s2.unsqueeze(-1)/s1.unsqueeze(-2)).clamp(max=8)


def features(item,arm,source):
    previous=[item[k].cuda() for k in ("prior_velocity","prior_disagreement","prior_defect")]
    base=[item[k].cuda() for k in ("current_wave","current_disagreement","current_defect")]+previous
    if arm!="direct":
        s1,s2=item["s1"].cuda(),item["s2"].cuda()
        if arm=="source":
            c11,c21=source
        elif arm=="diagonal":
            eye=torch.eye(s1.size(-1),device=s1.device)
            c11=c21=eye.expand(*s1.shape,eye.size(-1))
        else:
            c11,c21=(v.cuda() for v in item[arm])
        mapping=operator(c11,c21,s1,s2)
        for field in previous:
            u=transfer(mapping,field)
            base.append(remove_parallel(u-u.mean(1,keepdim=True),field))
    return torch.stack(base,-1)


@torch.inference_mode()
def collect(role,k,repeat):
    data=Episodes("dipred",role)
    rows=data.cases(200,role,42)
    if role=="fit":
        # One stratified release per source file. Development uses both original releases.
        rows=list({r["file"]:r for r in reversed(rows)}.values())[::-1]
    actual,branch=Strong(),Strong()
    physics=VorticityDefect()
    items=[]
    audit=[]
    for batch in groups(rows,3):
        seq=data.load(batch,200)
        x=seq[:,:,:20].contiguous()
        exc=[r["group"] for r in batch] if role=="fit" else None
        actual.begin(x,200,exc)
        branch.begin(x.repeat_interleave(k,0),200,[i for i in exc for _ in range(k)] if exc else None)
        physics.begin(x,"vortex")
        pending=None
        for t in range(0,max(WINDOWS)+20,20):
            h=actual.strong.h
            b,_=actual.native.draw(h)
            p=actual.strong.step(t,b,actual.gains)[0]
            if t not in WINDOWS and t+20 not in WINDOWS:
                continue
            defect=physics.fields(h,p,"vortex")[1]
            if t in WINDOWS:
                source_window,previous,prior_fields=pending
                assert source_window==t-20
                # All second-window Gaussian noise starts at zero, just like
                # the issued trajectory. Only the preceding release differs.
                branch.strong.h=previous
                child_b,_=branch.native.draw(previous)
                child=branch.strong.step(t,child_b,branch.gains)[0]
                for j,(parent,descendant,row) in enumerate(zip(previous.split(k),child.split(k),batch)):
                    seed=sample_seed(repeat+1,row["file"],row["start"],t)
                    perm=torch.randperm(k,generator=torch.Generator().manual_seed(seed),device="cpu").cuda()
                    c11,c21,s1,s2=relation(parent,descendant)
                    broken=relation(parent,descendant[perm])
                    ca=relation(parent[:k//2],descendant[:k//2])
                    cb=relation(parent[k//2:],descendant[k//2:])
                    rms=lambda z:float(z.square().mean().sqrt())
                    cosine=(ca[1]*cb[1]).sum()/(ca[1].norm()*cb[1].norm()).clamp_min(1e-12)
                    sd_gap=float((s2-broken[3]).abs().max())
                    if sd_gap>1e-6 or not torch.equal(c11,broken[0]):
                        raise ValueError("permuting complete child members changed the parent or child marginal")
                    audit.append(dict(role=role,file=row["file"],origin=row["start"],condition=row["re"],t=t,
                                      parent_rms=rms(s1),child_rms=rms(s2),shuffled_sd_gap=sd_gap,
                                      split_relation_cosine=float(cosine),cross_rms=rms(c21),shuffle_rms=rms(c21-broken[1])))
                    names=("prior_velocity","prior_disagreement","prior_defect","current_wave","current_disagreement","current_defect")
                    fields=(*prior_fields,p,b-p,defect)
                    values={name:(v[j]-v[j].mean(1,keepdim=True)).cpu() for name,v in zip(names,fields)}
                    arms=dict(paired=(c11.cpu(),c21.cpu()),broken=(broken[0].cpu(),broken[1].cpu()),
                              half_a=(ca[0].cpu(),ca[1].cpu()),half_b=(cb[0].cpu(),cb[1].cpu()))
                    items.append(dict(row=row,t=t,**values,**arms,s1=s1.cpu(),s2=s2.cpu(),p=p[j].cpu(),
                                      target=seq[j,:,20+t:40+t].cpu(),scale=float(x[j].square().mean().sqrt())))
                pending=None
            if t+20 in WINDOWS:
                member_history=h.repeat_interleave(k,0)
                draws=[]
                native=branch.native.native
                for single,row in zip(h,batch):
                    norm=((single[None]-native.mean)/native.std).expand(k,-1,-1,-1,-1).contiguous()
                    seed=sample_seed(repeat,row["file"],row["start"],t)
                    draws.append(native.net.rollout(norm,seed=seed,sign=1)*native.std+native.mean)
                branch.strong.h=member_history
                previous=branch.strong.step(t,torch.cat(draws),branch.gains)[0]
                pending=(t,previous,(p,b-p,defect))
    return items,audit


def probe(k,repeat):
    started=time.perf_counter()
    train,checks=collect("fit",k,repeat)
    shared=tuple(torch.stack([r["paired"][i] for r in train]).mean(0).cuda() for i in range(2))
    coeff={arm:fit(train,shared,arm,features) for arm in ARMS}
    names=sorted({r["row"]["file"] for r in train})
    n=len(train)
    del train
    print("fitted",n,"source boundary pairs",flush=True)
    dev,audit=collect("dev",k,repeat)
    if set(names)&{r["row"]["file"] for r in dev}:raise ValueError("fit/development overlap")
    rows=[]
    for entry in dev:
        p=entry["p"].cuda()[None]
        y=entry["target"].cuda()[None]
        for arm in ("strong",*ARMS):
            change=torch.zeros_like(p)
            if arm!="strong":
                f=features(entry,arm,shared)
                change=center(torch.einsum("ctyxk,ck->ctyx",f,coeff[arm])[None])
            record(rows,"single_diffusion",42,"dev",arm,[entry["row"]],entry["t"],p+change,y)
            rows[-1].update(increment_energy=float(change.square().mean()),signed_work=float((change*(y-p)).mean()))
    suffix=f"k{k}_n{repeat}"
    frame=pd.DataFrame(rows)
    frame.to_csv(ROOT/"results/matched"/f"joint_window_response_dev_{suffix}.csv.gz",index=False)
    pd.DataFrame(checks+audit).to_csv(ROOT/"results"/f"joint_window_response_identity_{suffix}.csv.gz",index=False)
    torch.save(dict(weights={a:w.cpu() for a,w in coeff.items()},shared=[s.cpu() for s in shared],
                    source_files=names,source_pairs=n,dev_pairs=len(dev),members=k,repeat=repeat,
                    offline_extra_sample_network_evaluations=8*k*(n+len(dev)),seconds=time.perf_counter()-started),
               ROOT/"weights"/f"joint_window_response_{suffix}.pt")
    print(frame.groupby(["arm","condition","file"]).mse.mean().groupby(["arm","condition"]).mean().groupby("arm").mean().sort_values().to_string(),flush=True)
    print(pd.DataFrame(audit)[["parent_rms","child_rms","split_relation_cosine","cross_rms","shuffle_rms"]].mean().to_dict(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--members",type=int,default=8)
    parser.add_argument("--repeat",type=int,default=872)
    args=parser.parse_args()
    if args.members<4 or args.members%2:parser.error("an even member count of four or more is required")
    configure("cuda")
    probe(args.members,args.repeat)
