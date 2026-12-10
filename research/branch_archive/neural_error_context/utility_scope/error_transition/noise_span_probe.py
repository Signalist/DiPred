"""Bound extra spatial-temporal room in offline antithetic native noise responses."""

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired
from issue_panel import cases, load_panel, read_selected, take_list
from kinematics_data import device, digest
from oracle_panel import metrics, patch, projection
from projected_phase import slices
from state_data import CHECKPOINT, Native


HERE=Path(__file__).resolve().parent
OUT=HERE/"noise"
CACHE=Path(os.getenv("DIPRED_NOISE_SPAN_CACHE","/tmp/dipred-registered-noise-span-v1"))
SEEDS=(801,1531,2377)
ARMS=("conditional_noise","shifted_noise","history","point_differences")


@torch.inference_mode()
def issue_offline():
    registered,prior=take_list()
    selected=registered[registered.phase.eq("development")].reset_index(drop=True)
    assert len(selected)==42
    original = {tuple(c[k] for k in ("phase","domain","file","member")):c for c in cases()}
    x,ids=read_selected(selected,original,0,20)
    assert ids==selected.history_sha.tolist()
    native=Native()
    # Native() selects the released precision. The historical corrector helper
    # enables cuDNN TF32 and would change the benchmark trajectory here.
    code=dict(code=digest(Path(__file__)),weights=digest(CHECKPOINT),registered=prior["origins"],
              shape=list(x.shape),history_sha=ids,seeds=list(SEEDS),
              sampler=digest(Path(inspect.getfile(type(native.net)))),
              signs=[1,-1],schedule=[99,66,33,0],
              cudnn_tf32=torch.backends.cudnn.allow_tf32,cudnn_deterministic=torch.backends.cudnn.deterministic)
    name=hashlib.sha256(json.dumps(code,sort_keys=True).encode()).hexdigest()[:22]
    name=CACHE/f"{name}.pt"
    if name.is_file():
        rec=torch.load(name,map_location="cpu")
        assert rec["identity"]==code and rec["denoises"]==42*7*4
        return rec,name
    proposal,zeros=[],[]
    paths=[]
    stage=[]
    kpass=native.net.net.register_forward_pre_hook(lambda _layer,args:stage.append(int(args[1][0])))
    try:
        for s in slices(len(x),batch=6):
            h=x[s].cuda()
            normal=(h-native.mean)/native.std
            rows=[]
            for seed,sign in ((0,0), *((k,j) for k in SEEDS for j in (1,-1))):
                stage.clear()
                out=native.net.rollout(normal,seed=seed,sign=sign)*native.std+native.mean
                assert stage==code["schedule"] and out.isfinite().all()
                paths.append(4*len(out))
                if sign:
                    rows.append(out.cpu())
                else:
                    zeros.append(out.cpu())
            proposal.append(torch.stack(rows,dim=1))
    finally:
        kpass.remove()
    count=sum(paths)
    assert len(paths)==49 and count==42*7*4
    rec=dict(identity=code,denoises=count,zero_denoises=42*4,noise_denoises=42*6*4,
             zero=torch.cat(zeros),noisy=torch.cat(proposal))
    CACHE.mkdir(parents=True,exist_ok=True)
    tmp=name.with_name(name.name+f".{os.getpid()}.tmp")
    torch.save(rec,tmp)
    tmp.replace(name)
    print("Issued",len(x),"histories with six offline perturbations and a separate zero check.",flush=True)
    return rec,name


def basis(items):
    bank=torch.stack(items,dim=-2).double()
    power=bank.square().sum(-1,keepdim=True).sqrt()
    bank=torch.where(power>1e-8,bank/power.clamp_min(1e-8),0)
    vals,u=torch.linalg.eigh(bank@bank.transpose(-1,-2))
    order=vals.flip(-1)
    vectors=(u.transpose(-1,-2)@bank).flip(-2)/order.clamp_min(1e-12).sqrt().unsqueeze(-1)
    active=order>torch.maximum(order[...,:1]*1e-6,order.new_tensor(1e-10))
    return vectors*active.unsqueeze(-1),active.sum(-1)


def remove(fields,common):
    return [v-((v.unsqueeze(-2)@common.transpose(-1,-2))@common).squeeze(-2) for v in fields]


def bank(directions,block):
    return [patch(p,block).double() for p in directions]


@torch.inference_mode()
def evaluate(rec):
    table,pool,meta=load_panel()
    use=torch.as_tensor(np.flatnonzero(table.phase.eq("development")),device="cuda")
    table=table.iloc[use.cpu().numpy()].reset_index(drop=True)
    assert table.history_sha.tolist()==rec["identity"]["history_sha"]
    raw=pool["native"][use]
    zeros=rec["zero"].cuda()
    drift=float((raw-zeros).abs().max())
    assert torch.equal(zeros,raw),drift
    results,variance=[],[]
    for s in slices(len(table),batch=6):
        ix=use[s]
        noisy=rec["noisy"][s].cuda()
        data={k:pool[k][ix] for k in ("native","ordinary_logit","strong_state_history","history_earlier",
                                     "history_fforma","history_empirical","strong_direct","linear","ordinary_ridge","y")}
        q,h,y = (data[k] for k in ("native","strong_state_history","y"))
        v=list(((noisy[:,::2]-noisy[:,1::2])*.5).unbind(dim=1))
        shifted=[d.unflatten(2,(4,5)).roll(2,dims=3).flatten(2,3) for d in v]
        shape=[data[k]-h for k in ("history_earlier","history_fforma","history_empirical")]
        deterministic=[data[k]-q for k in ("strong_direct","linear","ordinary_ridge")]
        tags=table.iloc[s].to_dict("records")
        noise=torch.stack(v,dim=1)
        r=noise.square().mean((1,2,3,4,5))
        values=torch.stack((r,(noisy-q[:,None]).square().mean((1,2,3,4,5)),(y-q).square().flatten(1).mean(1)),dim=1)
        variance.extend(dict(t,odd_energy=a,zero_departure_energy=b,native_mse=c)
                        for t,(a,b,c) in zip(tags,values.tolist()))
        for point in ("ordinary_logit","strong_state_history"):
            c=data[point]
            e=y-c
            for block in (5,20):
                common,rank0=basis(bank([q-data["ordinary_logit"],h-data["ordinary_logit"]],block))
                dc=projection(common,rank0,e,block)
                bank_data=dict(zip(ARMS,(v,shifted,shape,deterministic)))
                spaces={k:basis(remove(bank(values,block),common)) for k,values in bank_data.items()}
                rank=torch.stack([k[1] for k in spaces.values()]).amin(0).clamp(max=2)
                base=e-dc
                basic_rank=rank.float().flatten(1).mean(1)
                for arm in ("point","common",*ARMS):
                    if arm in ARMS:
                        corrected = base-projection(spaces[arm][0],rank,base,block)
                    elif arm=="common":
                        corrected=base
                    else:
                        corrected=e
                    risk=torch.cat((metrics(corrected),basic_rank[:,None]),dim=1).tolist()
                    key=("mse","dynamic","mean_field","lag1","lag4","late5","extra_rank")
                    results.extend(dict(t,anchor=point,block=block,arm=arm,**dict(zip(key,w)))
                                   for t,w in zip(tags,risk))
    return pd.DataFrame(results),pd.DataFrame(variance),meta,drift


def summary(raw):
    key=["role","domain","file","rate","stratum","anchor","block","arm"]
    cols=["mse","dynamic","mean_field","lag1","lag4","late5","extra_rank"]
    f=raw.groupby(key)[cols].mean().reset_index()
    f.to_csv(OUT/"files.csv",index=False)
    result=[]
    for (domain,stratum,point,block),a in f.groupby(["domain","stratum","anchor","block"]):
        for ref in ("point","common","shifted_noise","history","point_differences"):
            for metric in ("mse","dynamic","lag1","lag4"):
                r=paired(a[a.arm.isin(("conditional_noise",ref))],metric,"arm","conditional_noise",ref)
                result.append(dict(domain=domain,stratum=stratum,anchor=point,block=block,arm="conditional_noise",
                                   reference=ref,metric=metric,**r))
    pd.DataFrame(result).to_csv(OUT/"paired.csv",index=False)


def main(cache=None,cache_sha=None):
    device()
    if cache is None:
        rec,cache=issue_offline()
    else:
        assert cache_sha and digest(cache)==cache_sha
        rec=torch.load(cache,map_location="cpu")
        identity=rec["identity"]
        _,registered=take_list()
        assert identity["weights"]==digest(CHECKPOINT)
        assert identity["registered"]==registered["origins"]
        assert identity["seeds"]==list(SEEDS) and identity["signs"]==[1,-1]
        assert identity["schedule"]==[99,66,33,0] and not identity["cudnn_tf32"]
        assert identity["cudnn_deterministic"] and rec["denoises"]==42*7*4
        assert rec["noisy"].shape==(42,6,2,20,32,64)
    t,energy,prior,drift=evaluate(rec)
    assert len(t)==42*2*2*6
    OUT.mkdir(exist_ok=True)
    t.to_csv(OUT/"windows.csv.gz",index=False)
    energy.to_csv(OUT/"energy.csv",index=False)
    summary(t)
    r=dict(scoring_code=digest(Path(__file__)),offline_cache=cache.name,offline_cache_sha=digest(cache),
           windows=42,design=rec["identity"],
           original_activity_cache=prior["cache_sha"],future_read_only_after_offline_issue=True,
           zero_check_max_abs=drift,zero_identity_denoises=rec["zero_denoises"],
           offline_noise_denoises=rec["noise_denoises"],online_extra_native_denoises=0,
           targets_offline_only=True,confirmation_opened=0)
    (OUT/"receipt.json").write_text(json.dumps(r,indent=2)+"\n")
    print("Analyzed equal-rank offline noise geometry, with the deployed point protocol fixed.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scoring-cache",type=Path)
    p.add_argument("--cache-sha")
    a=p.parse_args()
    main(a.scoring_cache,a.cache_sha)
