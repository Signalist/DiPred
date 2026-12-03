"""Measure delayed-branch contributions with the original autoregressive DiPred trajectory."""
import argparse
import json

import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .conditional_window_corrector import plan_for
from .conditional_window_score import rollout_rows
from .data import Episodes, groups
from .downstream_residual import ARMS, LEARNERS, R, TAG, model_for
from .history_perturbation_score import aggregate, outpath, runtime, score, summarize
from .local_pulse_credit import FRAMES, PULSES, Trajectory
from .matched_full_score import KEYS, load
from .multiscale_residual_score import NativeOnly
from .output_residual_score import save
from .parent_innovation_denoising_score import gain_difference
from .six_window_feedback import LEADS

BATCH=4
MODES=("learned","zero","mean_only","reversed","opposite")
PROBE_ARMS=("future","field","joint")


def controls(native,dev,seeds):
    base=R/f"{TAG}_no_corrector_parts.csv.gz"
    if not base.is_file():
        vals,_=rollout_rows(native,dev,NativeOnly())
        save(vals,base,dict(sha256=sha(CHECKPOINT)))
    native_rows=pd.read_csv(base)
    assert len(native_rows)==144 and native_rows.weight_sha256.eq(sha(CHECKPOINT)).all()
    summary,fixed=[],[]
    for seed in seeds:
        merged=native_rows[KEYS+["mse"]].rename(columns={"mse":"no_corrector"})
        finals={}
        for arm in (*ARMS,"simple","parent"):
            _,chosen=model_for(native,seed,arm)
            d=pd.read_csv(outpath(seed,arm,"normal","parts",TAG))
            assert len(d)==144 and d.weight_sha256.eq(chosen["sha256"]).all()
            merged=merged.merge(d[KEYS+["mse"]].rename(columns={"mse":arm}),on=KEYS,validate="one_to_one")
            if arm=="parent":
                continue
            last,config=model_for(native,seed,arm,True)
            if chosen["selected"]==config["steps"]:
                final=d
            else:
                path=outpath(seed,arm,"last","parts",TAG)
                if not path.is_file():
                    vals,_=rollout_rows(native,dev,last)
                    save(vals,path,config)
                final=pd.read_csv(path)
                assert final.weight_sha256.eq(config["sha256"]).all()
            finals[arm]=final.groupby(["condition","file","lo","hi"]).mse.mean()
        for (lo,hi),table in merged.groupby(["lo","hi"]):
            by_re=aggregate(table,["no_corrector",*ARMS,"simple","parent"])
            for c,x in [("equal_Re",by_re.mean()),*by_re.iterrows()]:
                summary.append(dict(seed=seed,lo=lo,hi=hi,condition=c,**x.to_dict()))
        for (lo,hi),table in pd.DataFrame(finals).groupby(level=["lo","hi"]):
            for c in ("field","joint","reversed","simple"):
                rows=(-table).assign(field_energy=table[c])
                fixed.append(dict(seed=seed,lo=lo,hi=hi,candidate="future",control=c,**gain_difference(rows,"future",c)))
    pd.DataFrame(summary).to_csv(R/f"{TAG}_primary.csv",index=False)
    pd.DataFrame(fixed).to_csv(R/f"{TAG}_fixed_paired.csv",index=False)


def losses(q,y,v):
    error=q-y
    d=(error[:,:,4:]-error[:,:,:-4]).square()
    axes=(1,2,3,4)
    return torch.stack((error.square().mean(axes),d.mean(axes),(q-v).square().mean(axes)),dim=1)


@torch.inference_mode()
def probe(native,seed,data,role,arm):
    model,info=model_for(native,seed,arm,True)
    if role=="fit":
        batches=[(i,rows,burn,20*(burn+LEADS)) for i,(rows,burn) in enumerate(plan_for(data,seed)[:16])]
    else:
        batches=[(i,rows,0,200) for i,rows in enumerate(groups(data.cases(200,"dev"),BATCH))]
    result,energy=[],[]
    extra=0
    with Trajectory(native) as trace:
        for k,batch,burn,horizon in batches:
            seq=data.load(batch,horizon)
            history=seq[:,:,:20].contiguous()
            ctx=model.prepare(history)
            another=model.prepare(history.repeat(len(MODES),1,1,1,1)) if role=="dev" else None
            keys=[dict(seed=seed,role=role,learner=arm,batch=k,file=r["file"],origin=r["start"],condition=r["re"])
                  for r in batch]
            for t in range(0,horizon,FRAMES):
                trace.stages.clear()
                raw,a,b,delta=model.components(native,ctx,history,t)
                assert trace.stages==[99,66,33,0]
                learned=(raw+a+(b+delta)).contiguous()
                if t>=burn*FRAMES:
                    average=delta.mean(2,keepdim=True)
                    parts=(delta,torch.zeros_like(delta),average,delta.flip(2),-delta)
                    versions=[(raw+a+(b+term)).contiguous() for term in parts]
                    truth=seq[:,:,t+FRAMES:t+2*FRAMES]
                    scale=(1,2,3,4)
                    moments=torch.stack((delta.square().mean(scale),
                                         (delta-average).square().mean(scale),
                                         delta[:,:,:10].square().mean(scale),
                                         delta[:,:,10:].square().mean(scale)),dim=1)
                    for key,v in zip(keys,moments.tolist()):
                        energy.append(dict(**key,t=t,msq=v[0],wave_msq=v[1],early_msq=v[2],late_msq=v[3]))
                    for mode,out in zip(MODES,versions):
                        for k0,value in zip(keys,losses(out,truth,learned).tolist()):
                            result.append(dict(**k0,t=t,scope="current",mode=mode,mse=value[0],
                                               four_frame_mse=value[1],change_msq=value[2]))
                    if role=="dev" and t in PULSES:
                        packed=torch.cat(versions,dim=0).contiguous()
                        next_field,_=trace.issue(model,another,packed,t+FRAMES)
                        extra+=4*len(packed)
                        pieces=next_field.split(len(batch),dim=0)
                        y=seq[:,:,t+2*FRAMES:t+3*FRAMES]
                        for mode,out in zip(MODES,pieces):
                            for key,value in zip(keys,losses(out,y,pieces[0]).tolist()):
                                result.append(dict(**key,t=t,scope="next",mode=mode,mse=value[0],
                                                   four_frame_mse=value[1],change_msq=value[2]))
                history=learned
        expected=sum(4*len(b)*(h//FRAMES) for _,b,_,h in batches)
        assert trace.calls==expected+extra
        if role=="dev":
            assert extra==sum(len(b)*len(PULSES)*len(MODES)*4 for _,b,_,_ in batches)
    return result,energy,dict(role=role,seed=seed,learner=arm,normal_calls=expected,
                              additional_probe_calls=extra,checkpoint=info["sha256"])


def summarize_probe(raw,energies):
    table,stats=[],[]
    for (seed,role,learner,scope),g in raw.groupby(["seed","role","learner","scope"]):
        if role=="dev":
            g=g[g.t.ge(20)]
        for metric in ("mse","four_frame_mse"):
            all_modes=g.groupby(["condition","file","mode"])[metric].mean().unstack("mode")
            for c in MODES[1:]:
                values=(-all_modes).assign(field_energy=all_modes[c])
                table.append(dict(seed=seed,role=role,learner=learner,scope=scope,metric=metric,
                                  candidate="learned",control=c,**gain_difference(values,"learned",c)))
    for (seed,role,learner),g in energies.groupby(["seed","role","learner"]):
        if role=="dev":
            g=g[g.t.ge(20)]
        pooled=aggregate(g,["msq","wave_msq","early_msq","late_msq"])
        for c,v in [("equal_Re",pooled.mean()),*pooled.iterrows()]:
            stats.append(dict(seed=seed,role=role,learner=learner,condition=c,rms=v.msq**.5,
                              wave_fraction=v.wave_msq/v.msq if v.msq else 0.,
                              early_rms=v.early_msq**.5,late_rms=v.late_msq**.5))
    result=pd.DataFrame(table)
    result.to_csv(R/f"{TAG}_probe_paired.csv",index=False)
    pd.DataFrame(stats).to_csv(R/f"{TAG}_branch_stats.csv",index=False)
    print(result.query('role=="dev" and metric=="mse"').round(5).to_string(index=False),flush=True)


def gradient_blocks(p,truth,g_future,unit):
    residual=p-truth
    g_now=2*residual/(p[0].numel()*unit.square())
    arrays={"all":(g_now,g_future),"early":(g_now[:,:,:10],g_future[:,:,:10]),
            "late":(g_now[:,:,10:],g_future[:,:,10:]),
            "mean":(g_now.mean(2,keepdim=True).expand_as(g_now),g_future.mean(2,keepdim=True).expand_as(g_future)),
            "wave":(g_now-g_now.mean(2,keepdim=True),g_future-g_future.mean(2,keepdim=True))}
    out=[]
    for kind,(a,b) in arrays.items():
        a,b=a.flatten(1),b.flatten(1)
        aa,bb=a.square().sum(1),b.square().sum(1)
        cosine=(a*b).sum(1)/(aa*bb).sqrt().clamp_min(1.e-20)
        out.append((kind,torch.stack((aa,bb,cosine),dim=1).detach().tolist()))
    return out


@torch.no_grad()
def gradient_audit(native,dev,seed):
    """Compare the present and child gradients on the same original full-model release."""
    core,hash_value,_=load(native,"independent",seed)
    core.requires_grad_(False)
    cases=dev.cases(200,"dev")
    result=[]
    with Trajectory(native) as run:
        for batch in groups(cases,BATCH):
            seq=dev.load(batch,200)
            h=seq[:,:,:20].contiguous()
            ctx=core.prepare(h)
            units=ctx[1]
            for t in range(0,180,FRAMES):
                p,_=run.issue(core,ctx,h,t)
                if t in PULSES:
                    y0=seq[:,:,t+FRAMES:t+2*FRAMES]
                    y1=seq[:,:,t+2*FRAMES:t+3*FRAMES]
                    with torch.enable_grad():
                        variable=p.detach().requires_grad_(True)
                        child,_=run.issue(core,ctx,variable,t+FRAMES)
                        objective=((child-y1)/units).square().mean((1,2,3,4)).sum()
                        adjoint,=torch.autograd.grad(objective,variable)
                    for kind,values in gradient_blocks(p,y0,adjoint,units):
                        for case,(base,future,cosine) in zip(batch,values):
                            result.append(dict(seed=seed,file=case["file"],condition=case["re"],origin=case["start"],
                                               t=t,kind=kind,now_msq=base,child_msq=future,
                                               cosine=cosine,opposed=cosine<0))
                h=p
        assert run.calls==len(cases)*4*(9+len(PULSES))
    return result,dict(seed=seed,role="dev",calls=run.calls,model=hash_value)


def summarize_gradients(rows):
    d=pd.DataFrame(rows)
    d.to_csv(R/f"{TAG}_gradient_files.csv.gz",index=False)
    output=[]
    for (seed,kind),q in d.groupby(["seed","kind"]):
        re=aggregate(q,["now_msq","child_msq","cosine","opposed"])
        for c,v in [("equal_Re",re.mean()),*re.iterrows()]:
            output.append(dict(seed=seed,kind=kind,condition=c,future_rms=v.child_msq**.5,
                               current_rms=v.now_msq**.5,cosine=v.cosine,opposed_fraction=v.opposed))
    states=pd.DataFrame(output)
    states.to_csv(R/f"{TAG}_gradient_summary.csv",index=False)
    print(states.query('condition=="equal_Re"').round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("score","summary","probe","gradient","runtime"))
    p.add_argument("--seeds",type=int,nargs="+",default=(42,))
    a=p.parse_args()
    if a.task=="summary":
        summarize(a.seeds,TAG,LEARNERS,model_for)
        raise SystemExit
    native=Native()
    dev=Episodes("dipred","dev")
    if a.task=="score":
        for seed in a.seeds:
            score(native,dev,seed,TAG,LEARNERS,model_for)
        controls(native,dev,a.seeds)
    elif a.task=="runtime":
        for seed in a.seeds:
            runtime(native,dev,seed,TAG,LEARNERS,model_for)
    elif a.task=="gradient":
        rows,budget=[],[]
        for seed in a.seeds:
            values,meta=gradient_audit(native,dev,seed)
            rows.extend(values)
            budget.append(meta)
        summarize_gradients(rows)
        (R/f"{TAG}_gradient_budget.json").write_text(json.dumps(budget,indent=2)+"\n")
    else:
        source=Episodes("dipred","fit")
        rows,energies,budget=[],[],[]
        for seed in a.seeds:
            for arm in PROBE_ARMS:
                for role,data in (("fit",source),("dev",dev)):
                    x,y,m=probe(native,seed,data,role,arm)
                    rows.extend(x)
                    energies.extend(y)
                    budget.append(m)
        d,e=pd.DataFrame(rows),pd.DataFrame(energies)
        d.to_csv(R/f"{TAG}_probe_files.csv.gz",index=False)
        e.to_csv(R/f"{TAG}_branch_files.csv.gz",index=False)
        (R/f"{TAG}_probe_budget.json").write_text(json.dumps(budget,indent=2)+"\n")
        summarize_probe(d,e)
