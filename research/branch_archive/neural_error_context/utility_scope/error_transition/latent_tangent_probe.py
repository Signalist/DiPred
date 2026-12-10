"""Carry a lawful initial-latent JVP during each original native denoising call."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired
from episode_data import Support
from issue_panel import cases, load_panel, read_selected, take_list
from kinematics_data import device, digest
from noise_span_probe import CACHE, bank, basis, remove
from oracle_panel import metrics, projection
from projected_phase import short_issues, slices
from state_data import CHECKPOINT, Native


HERE=Path(__file__).resolve().parent
OUT=HERE/"latent_tangent"
SEED=801
ARMS=("error_tangent","normal_tangent","shifted_tangent","history","point_differences")
STEPS=(99,66,33,0)


@torch.no_grad()
def native_map(native,condition,initial):
    z=initial
    for n,t in enumerate(reversed(range(4))):
        alpha=native.net.abar[t]
        labels=torch.full((len(condition),),STEPS[n],device=condition.device,dtype=torch.long)
        clean=native.net.net(z,labels,condition)
        eps=(z-alpha.sqrt()*clean)/(1-alpha).sqrt()
        previous=native.net.abar[t-1] if t else z.new_tensor(1.)
        z=previous.sqrt()*clean+(1-previous).sqrt()*eps
    return z*native.std+native.mean


def unit(v):
    return v/v.square().mean((1,2,3,4),keepdim=True).sqrt().clamp_min(1e-7)


def allowed(x,helper):
    a=short_issues(x,helper).unflatten(2,(3,4))
    a=(a-a.mean(3,keepdim=True)).flatten(2,3)
    return unit(torch.cat((a,a[:,:,4:]),dim=2))


def generator(x):
    k=torch.Generator(device=x.device).manual_seed(SEED)
    return torch.randn(x.shape,device=x.device,dtype=x.dtype,generator=k)


@torch.no_grad()
def jvp(native,cond,direction):
    fw=torch.autograd.forward_ad
    with fw.dual_level():
        z=fw.make_dual(torch.zeros_like(cond),direction)
        primal,tangent=fw.unpack_dual(native_map(native,cond,z))
        assert tangent is not None and tangent.isfinite().all()
    return primal,tangent


def issue(meta):
    table,original=take_list()
    selected=table[table.phase.eq("development")].reset_index(drop=True)
    index={tuple(c[k] for k in ("phase","domain","file","member")):c for c in cases()}
    x,identity=read_selected(selected,index,0,20)
    assert identity==meta["design"]["history_sha"]==selected.history_sha.tolist()
    input_code=dict(code=digest(Path(__file__)),weights=digest(CHECKPOINT),observation_ids=identity,
                    origins=original["origins"],seed=SEED,schedule=list(STEPS),readout_input="known_history")
    name=CACHE/(hashlib.sha256(json.dumps(input_code,sort_keys=True).encode()).hexdigest()[:22]+"-tangent.pt")
    if name.is_file():
        rec=torch.load(name,map_location="cpu")
        assert rec["identity"]==input_code
        return rec,name
    helper=Support()
    native=Native()
    assert torch.backends.cudnn.deterministic and not torch.backends.cudnn.allow_tf32
    tracks={"error":[],"normal":[]}
    primals, audits=[],[]
    timing=[]
    order=[]
    count=0
    hook=native.net.net.register_forward_pre_hook(lambda _net,args:order.append(int(args[1][0])))
    try:
        for s in slices(len(x),batch=6):
            obs=x[s].cuda()
            cond=(obs-native.mean)/native.std
            data=(allowed(obs,helper),generator(cond))
            for name_,d in zip(("error","normal"),data):
                order.clear()
                torch.cuda.synchronize()
                before=time.monotonic()
                physical,j=jvp(native,cond,d)
                torch.cuda.synchronize()
                timing.append(dict(variant=name_,count=len(obs),ms=(time.monotonic()-before)*1000))
                assert order==list(STEPS)
                count+=len(order)*len(obs)
                if name_=="error":
                    p=physical
                    primals.append(p.cpu())
                else:
                    assert torch.equal(physical,p)
                tracks[name_].append(j.cpu())
            if s.start==0:
                eps=.003
                order.clear()
                fd=(native_map(native,cond,eps*d)-native_map(native,cond,-eps*d))/(2*eps)
                assert order==list(STEPS)*2
                relative=float((j-fd).norm()/j.norm().clamp_min(1e-8))
                assert relative<.035,relative
                audits.append(dict(windows=len(obs),epsilon=eps,relative_l2=relative,offline_denoises=len(order)*len(obs)))
    finally:
        hook.remove()
    assert count==len(x)*2*4
    rec=dict(identity=input_code,primal=torch.cat(primals),fields={k:torch.cat(v) for k,v in tracks.items()},
             jvp_primal_denoises=count,timing=timing,validation=audits)
    CACHE.mkdir(parents=True,exist_ok=True)
    torch.save(rec,name)
    print("Carried each tangent through exactly four denoisers on",len(x),"real observation windows.",flush=True)
    return rec,name


@torch.inference_mode()
def evaluate(rec,original):
    table,pool,prior=load_panel()
    index=torch.as_tensor(np.flatnonzero(table.phase.eq("development")),device="cuda")
    table=table.iloc[index.cpu().numpy()].reset_index(drop=True)
    assert table.history_sha.tolist()==rec["identity"]["observation_ids"]
    assert torch.equal(pool["native"][index],rec["primal"].cuda())
    large=(original["noisy"][:,0]-original["noisy"][:,1])*.5
    d=rec["fields"]["normal"].flatten(1)
    v=large.flatten(1)
    agree=(d*v).sum(1)/(d.norm(dim=1)*v.norm(dim=1)).clamp_min(1e-12)
    overlap=table.assign(initial_tangent_vs_unit_noise_cosine=agree.numpy())
    all_rows=[]
    for s in slices(len(table),batch=6):
        n=index[s]
        get=lambda name:pool[name][n]
        h,q,c,y = (get(name) for name in ("strong_state_history","native","ordinary_logit","y"))
        e0=rec["fields"]["error"][s].cuda()
        g0=rec["fields"]["normal"][s].cuda()
        roll=e0.unflatten(2,(4,5)).roll(2,dims=3).flatten(2,3)
        bank_=dict(error_tangent=[e0],normal_tangent=[g0],shifted_tangent=[roll],
                   history=[get(k)-h for k in ("history_earlier","history_fforma","history_empirical")],
                   point_differences=[get(k)-q for k in ("strong_direct","linear","ordinary_ridge")])
        tags=table.iloc[s].to_dict("records")
        for anchor,base in (("ordinary_logit",c),("strong_state_history",h)):
            e=y-base
            for b in (5,20):
                common,nr=basis(bank([q-c,h-c],b))
                already=e-projection(common,nr,e,b)
                domains={k:basis(remove(bank(f,b),common)) for k,f in bank_.items()}
                rank=torch.stack([v[1] for v in domains.values()]).amin(0).clamp(max=1)
                results=dict(point=e, common=already)
                for arm,(a,_) in domains.items():
                    results[arm]=already-projection(a,rank,already,b)
                for name,r in results.items():
                    cols=("mse","dynamic","mean_field","lag1","lag4","late5")
                    all_rows.extend(dict(info,anchor=anchor,block=b,arm=name,**dict(zip(cols,values)))
                                    for info,values in zip(tags,metrics(r).tolist()))
    return pd.DataFrame(all_rows),overlap,prior


def summarize(raw):
    keys=["role","domain","file","rate","stratum","anchor","block","arm"]
    f=raw.groupby(keys)[["mse","dynamic","mean_field","lag1","lag4","late5"]].mean().reset_index()
    f.to_csv(OUT/"files.csv",index=False)
    out=[]
    for (domain,stratum,anchor,block),v in f.groupby(["domain","stratum","anchor","block"]):
        for arm in ("error_tangent","normal_tangent"):
            for ref in sorted(set(v.arm)-{arm}):
                for m in ("mse","dynamic","lag4"):
                    z=paired(v[v.arm.isin((arm,ref))],m,"arm",arm,ref)
                    out.append(dict(domain=domain,stratum=stratum,anchor=anchor,block=block,arm=arm,reference=ref,metric=m,**z))
    pd.DataFrame(out).to_csv(OUT/"paired.csv",index=False)


def main():
    device()
    baseline=HERE/"noise/receipt.json"
    meta=json.loads(baseline.read_text())
    cache=CACHE/meta["offline_cache"]
    assert digest(cache)==meta["offline_cache_sha"]
    compared=torch.load(cache,map_location="cpu")
    rec,path=issue(meta)
    rows,overlap,prior=evaluate(rec,compared)
    assert len(rows)==42*2*2*7
    OUT.mkdir(exist_ok=True)
    overlap.to_csv(OUT/"finite_alignment.csv",index=False)
    rows.to_csv(OUT/"windows.csv.gz",index=False)
    summarize(rows)
    pd.DataFrame(rec["timing"]).to_csv(OUT/"time.csv",index=False)
    data=dict(identity=rec["identity"],offline_reference=digest(baseline),cache=path.name,cache_sha=digest(path),
              models=["error","normal"],native_per_variant=4,bitwise_primal=True,issue_window_checks=rec["validation"],
              all_scored_primal_denoises=rec["jvp_primal_denoises"],no_new_trajectory_per_variant=True,
              new_native_calls_for_oracle_coefficients=0,confirmation_opened=0,activity_cache=prior["cache_sha"])
    (OUT/"receipt.json").write_text(json.dumps(data,indent=2)+"\n")
    print("Scored the legal single-trajectory tangent directions and matched real forecast controls.",flush=True)


if __name__=="__main__":
    main()
