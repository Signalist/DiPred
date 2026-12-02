"""Evaluate the compact full-residual candidate and controls on their own DiPred histories."""
import argparse
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, Native, records, sha
from .contrast_evolution_score import components
from .data import Episodes, ROOT
from .full_residual import FullResidual, weights
from .matched_absolute_control import ABSOLUTE_VARIANT
from .matched_simple_control import (INDEPENDENT_VARIANT, ORDERED_VARIANT, SimpleInfo, curriculum, paths,
                                    schedule_digest, verify_reference)
from .prefix_state_summary import baseline
from .simple_res_correspondence_score import load as standard
from .simple_res_dynamics import issue
from .simple_res_pool_long import paths as compact_paths

TAG="matched_full_comparison"
R=ROOT/"results"
ARMS=("ordered","independent","matched_simple")
ALL_ARMS=(*ARMS,"direct_future")
PERIODS=((1,20),(21,40),(21,200),(161,200),(201,400),(1,400))
KEYS=["condition","file","origin","lo","hi"]


def load(native,arm,seed):
    if arm=="matched_simple":
        path,resume,_=paths(seed)
        ck=torch.load(path,map_location="cpu")
        end=torch.load(resume,map_location="cpu")
        assert ck["config"]==end["config"]
        assert ck["config"]["backbone"]==sha(CHECKPOINT)
        assert end["step"]==ck["config"]["steps"]
        assert ck["step"]==min(end["curve"],key=lambda v:v["dev_primary"])["step"]
        model=SimpleInfo().cuda()
    else:
        kind="temporal" if arm=="ordered" else "independent"
        variant=ORDERED_VARIANT if kind=="temporal" else INDEPENDENT_VARIANT
        objective="direct"
        if arm=="direct_future":
            variant=ABSOLUTE_VARIANT
            objective="future"
        path=weights(32,kind,objective,seed,variant)
        ck=torch.load(path,map_location="cpu")
        assert ck["backbone_sha256"]==sha(CHECKPOINT)
        assert ck["config"]["objective"]==objective
        model=FullResidual(32,kind,architecture="decoder",target=objective).cuda()
    model.load_state_dict(ck["model"])
    return model.eval(),sha(path),path.stat().st_size


def name(arm,seed):
    return f"{TAG}_{arm}_{seed}"


@torch.inference_mode()
def score(native,dev,arm,seed):
    net,checksum,_=load(native,arm,seed)
    part=[]
    changes=[]
    trace=[]

    def observe(_,args):
        if len(trace)==0:
            assert args[0].count_nonzero()==0
        trace.append(int(args[1][0]))

    hook=native.net.net.register_forward_pre_hook(observe)
    try:
        for case in dev.cases(400,"dev"):
            truth=dev.load([case],400)
            h=truth[:,:,:20].contiguous()
            ctx=net.prepare(h)
            errors=[]
            prev=None
            for i in range(0,400,20):
                trace.clear()
                b,a,c=net.issue(native,ctx,h,i)
                assert trace==[99,66,33,0]
                correction=a+c
                h=(b+correction).contiguous()
                target=truth[:,:,20+i:40+i]-b
                errors.append(h-truth[:,:,20+i:40+i])
                pair=(correction,target)
                z=tuple(v[:,:,4:]-v[:,:,:-4] for v in pair)
                row={**{key:case[k] for key,k in (("file","file"),("condition","re"),("origin","start"))},"t":i}
                tests=[("within",*z)]
                if prev is not None:
                    cross=tuple(x[:,:,:5].mean(2)-y[:,:,-5:].mean(2) for x,y in zip(pair,prev))
                    tests.append(("boundary",*cross))
                for kind,actual,label in tests:
                    changes.append(dict(**row,kind=kind,mse=float((actual-label).square().mean()),
                                        energy=float(label.square().mean())))
                prev=pair
            for lo,hi in PERIODS:
                c=components(errors[(lo-1)//20:hi//20])
                part.append(dict(condition=case["re"],file=case["file"],origin=case["start"],lo=lo,hi=hi,**c))
    finally:
        hook.remove()
    for label,rows in (("parts",part),("change",changes)):
        pd.DataFrame(rows).assign(weight_sha256=checksum).to_csv(R/f"{name(arm,seed)}_{label}.csv.gz",index=False)
    print(arm,seed,"scored",len(part),len(changes),flush=True)


def check_budget(seed,arms):
    plan=curriculum(SimpleNamespace(rows=records("train")),seed)
    verified=verify_reference(plan,seed,"independent",INDEPENDENT_VARIANT)
    assert verified
    if "ordered" in arms:
        assert verify_reference(plan,seed,"temporal",ORDERED_VARIANT)
    calls=sum(4*len(x)*(n+d) for x,n,d in plan)
    simple=torch.load(paths(seed)[1],map_location="cpu")
    assert simple["config"]["schedule"]==schedule_digest(plan)
    assert simple["config"]["independent_reference"]==verified and simple["calls"]==calls
    candidates=[(kind,objective,variant) for label,kind,objective,variant in (
        ("ordered","temporal","direct",ORDERED_VARIANT),
        ("independent","independent","direct",INDEPENDENT_VARIANT),
        ("direct_future","independent","future",ABSOLUTE_VARIANT)) if label in arms]
    for kind,objective,variant in candidates:
        path=weights(32,kind,objective,seed,variant)
        c=torch.load(path.with_name(path.stem+"_resume.pt"),map_location="cpu")
        assert c["backbone_sample_calls"]==calls and c["extra_label_calls"]==0
        assert [(p["start_window"],p["unroll"]) for p in c["progress"]]==[(n,d) for _,n,d in plan]
        assert c["step"]==simple["step"]
    return calls


def summary(seeds,arms):
    if "matched_simple" not in arms or "independent" not in arms:
        raise ValueError("budget comparisons need both the matched Simple and independent architecture")
    if "direct_future" in arms:
        tag=f"{TAG}_absolute_control"
    else:
        tag=TAG if set(arms)==set(ARMS) else f"{TAG}_independent_replication"
    outcome,changes,per_file=[],[],[]
    ledger=[]
    for seed in seeds:
        calls=check_budget(seed,arms)
        ledger.append(dict(seed=seed,backbone_training_sample_calls=calls,extra_label_calls=0))
        data={arm:pd.read_csv(R/f"{name(arm,seed)}_parts.csv.gz") for arm in arms}
        refs={**data,**{arm:baseline(arm,seed,False) for arm in ("simple","pool_fixed","no_corrector")}}
        for arm,d in data.items():
            m=pd.read_csv(R/f"{name(arm,seed)}_change.csv.gz")
            for (kind,lo,hi) in ((k,a,b) for k in ("within","boundary") for a,b in PERIODS if a>1 or k=="within"):
                short=m[(m.kind==kind)&(m.t>=lo-1)&(m.t<hi)]
                files=short.groupby(["condition","file"])[["mse","energy"]].mean()
                by_re=files.groupby(level=0).mean()
                for re,v in [("equal_Re",by_re.mean()),*by_re.iterrows()]:
                    changes.append(dict(seed=seed,arm=arm,relation=kind,lo=lo,hi=hi,condition=re,mse=v.mse,
                                        energy=v.energy,explained_pct=100*(1-v.mse/v.energy)))
            for control,other in refs.items():
                if arm==control:
                    continue
                j=d.merge(other[KEYS+["mse","within"]],on=KEYS,suffixes=("","_ref"),validate="one_to_one")
                for (lo,hi),q in j.groupby(["lo","hi"]):
                    assert len(q)==24
                    f=q.groupby(["condition","file"])[["mse","mse_ref","within","within_ref"]].mean()
                    if (lo,hi)==(21,200):
                        per_file.append(f.assign(seed=seed,arm=arm,control=control).reset_index())
                    per_re=f.groupby(level=0).mean()
                    for re,v in [("equal_Re",per_re.mean()),*per_re.iterrows()]:
                        outcome.append(dict(seed=seed,arm=arm,control=control,lo=lo,hi=hi,condition=re,
                            mse=v.mse,mse_ref=v.mse_ref,gain_pct=100*(1-v.mse/v.mse_ref),
                            within_pp=100*(v.within_ref-v.within)/v.mse_ref))
    boot=[]
    for (arm,control),g in pd.concat(per_file).groupby(["arm","control"]):
        f=g.groupby(["condition","file"])[["mse","mse_ref"]].mean()
        mean=f.groupby(level=0).mean().mean()
        rng=np.random.default_rng(3785)
        samples=[]
        for _,q in f.groupby(level=0):
            arr=q.to_numpy()
            samples.append(arr[rng.integers(len(q),size=(10000,len(q)))].mean(1))
        a,b=np.mean(samples,axis=0).T
        l,h=np.percentile(100*(1-a/b),[2.5,97.5])
        boot.append(dict(arm=arm,control=control,gain_pct=100*(1-mean.mse/mean.mse_ref),
                         p025=l,p975=h,files=len(f),better=int((f.mse<f.mse_ref).sum()),seeds=len(seeds)))
    table=pd.DataFrame(boot)
    for suffix,records in (("summary",outcome),("changes",changes),("paired",boot)):
        pd.DataFrame(records).to_csv(R/f"{tag}_{suffix}.csv",index=False)
    (R/f"{tag}_training_budget.json").write_text(json.dumps(ledger,indent=2)+"\n")
    print(table.round(4).to_string(index=False),flush=True)


@torch.inference_mode()
def runtime(native,dev,seed,arms=ARMS):
    heads={a:load(native,a,seed) for a in arms}
    for arm in ("simple","pool_fixed"):
        h,d=standard(f"long_{arm}",seed,native)
        heads[arm]=(h,d,compact_paths(arm,seed)[0].stat().st_size)
    case=dev.load(dev.cases(200,"dev")[:1],0).contiguous()

    def run(arm):
        net=heads[arm][0]
        h=case
        if arm in ALL_ARMS:
            ctx=net.prepare(case)
            for t in range(0,200,20):
                b,c,d=net.issue(native,ctx,h,t)
                h=(b+c+d).contiguous()
        else:
            for _ in range(10):
                h,_=issue(net,native,h,"simple")
        return h

    timed=list(heads)
    for a in timed:
        for _ in range(3):
            run(a)
    rows=[]
    for repeat in range(15):
        j=repeat%len(timed)
        for a in timed[j:]+timed[:j]:
            torch.cuda.synchronize()
            before=torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            h=run(a)
            end.record()
            end.synchronize()
            model,digest,size=heads[a]
            params=sum(v.numel() for v in model.parameters())
            rows.append(dict(arm=a,seed=seed,repeat=repeat,h200_ms=start.elapsed_time(end),
               extra_peak_mib=(torch.cuda.max_memory_allocated()-before)/2**20,
               params=params,parameter_bytes=params*4,checkpoint_bytes=size,
               weight_sha256=digest,device=torch.cuda.get_device_name()))
            del h
    t=pd.DataFrame(rows)
    t.to_csv(R/f"{TAG}_{seed}_runtime.csv",index=False)
    print(t.groupby("arm").median(numeric_only=True).round(5).to_string(),flush=True)


def audit(native,dev,seed,arms=ARMS):
    initial=dev.load(dev.cases(200,"dev")[:1],0).contiguous()
    trace=[]
    rows=[]
    probe=torch.Generator(device="cuda").manual_seed(641)
    simple,_,_=load(native,"matched_simple",seed)
    z=torch.randn(1,8,20,32,64,device="cuda",generator=probe)
    meta=torch.randn(1,54,32,64,device="cuda",generator=probe)
    dense=simple.net[0](torch.cat((z,meta.unsqueeze(2).expand(-1,-1,20,-1,-1)),dim=1))
    factorized=simple.first_layer(z,meta)
    torch.testing.assert_close(factorized,dense,rtol=2e-5,atol=1e-5)
    parity=float((dense-factorized).abs().max())

    def observe(_,args):
        if len(trace)%4==0:
            assert args[0].count_nonzero()==0
        trace.append(int(args[1][0]))

    hook=native.net.net.register_forward_pre_hook(observe)
    try:
        for arm in arms:
            model,checksum,_=load(native,arm,seed)
            trace.clear()
            ctx=model.prepare(initial)
            raw,a,c=model.issue(native,ctx,initial,0)
            first=(raw+a+c).contiguous()
            raw,a,c=model.issue(native,ctx,first,20)
            gradient,=torch.autograd.grad((raw+a+c).square().mean(),first)
            assert trace==[99,66,33,0]*2 and gradient.isfinite().all() and gradient.norm()>0
            slots=[]
            if arm!="matched_simple":
                x=torch.randn(20,model.width,8,16,device="cuda",generator=probe)
                with torch.no_grad():
                    baseline_=model.blocks[0](x,1)
                    altered=x.clone()
                    altered[10]+=altered[10]*.1+.2
                    d=(model.blocks[0](altered,1)-baseline_).abs().amax((1,2,3))
                slots=d.nonzero().flatten().tolist()
                assert slots==([9,10,11] if arm=="ordered" else [10])
            rows.append(dict(arm=arm,seed=seed,params=sum(p.numel() for p in model.parameters()),
                weight_sha256=checksum,native_labels=list(trace),later_to_first_gradient=float(gradient.norm()),
                changed_encoded_frame_indices=slots,first_layer_max_discrepancy=parity if arm=="matched_simple" else None))
    finally:
        hook.remove()
    assert all(not p.requires_grad for p in native.net.parameters())
    (R/f"{TAG}_{seed}_audit.json").write_text(json.dumps(rows,indent=2)+"\n")
    print(rows,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("score","summary","runtime","audit"))
    p.add_argument("--seeds",nargs="+",type=int,default=(42,))
    p.add_argument("--arms",nargs="+",choices=ALL_ARMS,default=ARMS)
    a=p.parse_args()
    if a.task=="summary":
        summary(a.seeds,a.arms)
    else:
        n=Native()
        ds=Episodes("dipred","dev")
        for seed in a.seeds:
            if a.task in ("runtime","audit"):
                {"runtime":runtime,"audit":audit}[a.task](n,ds,seed,a.arms)
            else:
                for arm in a.arms:
                    score(n,ds,arm,seed)
