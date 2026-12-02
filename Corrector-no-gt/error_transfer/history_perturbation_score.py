"""Evaluate natural rollouts and matched next-window responses to controlled training histories."""
import argparse
import json
import shutil

import pandas as pd
import torch

from flow import Native
from .conditional_window_score import BATCH, rollout_rows, timing_rows
from .data import Episodes, groups
from .history_perturbation_training import ARMS, R, TAG, perturbation, protocol, trained
from .matched_full_score import KEYS
from .matched_temporal_credit import Runner
from .output_residual_score import model_for as full_control, save
from .parent_innovation_denoising_score import gain_difference

ALTS=(*ARMS,"field","simple","parent")
PULSES=(20,80,160)
STATES=(("nominal",0),("ordered",1),("ordered",-1),("reversed",1),("reversed",-1))


def model_for(native,seed,arm,last=False,tag=TAG):
    if arm in ARMS:
        return trained(native,seed,arm,last,tag)
    return full_control(native,arm,seed,"normal")


def outpath(seed,arm,action,suffix,tag=TAG):
    return R/f"{tag}_{seed}_{arm}_{action}_{suffix}.csv.gz"


def score(native,dev,seed,tag=TAG,learners=ARMS,loader=model_for):
    for arm in (*learners,"field","simple","parent"):
        net,meta=loader(native,seed,arm,tag=tag)
        if tag!=TAG and arm not in learners:
            references=[outpath(seed,arm,"normal",part,TAG) for part in ("parts","motion")]
            if all(p.is_file() for p in references):
                verified=[pd.read_csv(p) for p in references]
                if all(len(d)==n and d.weight_sha256.eq(meta["sha256"]).all() and d.batch_size.eq(BATCH).all()
                       for d,n in zip(verified,(144,936))):
                    for original,part in zip(references,("parts","motion")):
                        shutil.copy2(original,outpath(seed,arm,"normal",part,tag))
                    print("score",seed,arm,"reuses identical natural rollout",flush=True)
                    continue
        actions=("normal","last") if arm in learners and meta["selected"]!=meta["steps"] else ("normal",)
        for action in actions:
            if action=="last":
                net,meta=loader(native,seed,arm,True,tag)
            paths = [outpath(seed,arm,action,suffix,tag) for suffix in ("parts","motion")]
            if all(p.is_file() for p in paths):
                cached = [pd.read_csv(p) for p in paths]
                if all(len(d)==n and d.weight_sha256.eq(meta["sha256"]).all() and d.batch_size.eq(BATCH).all()
                       for d,n in zip(cached,(144,936))):
                    print("score",seed,arm,action,"reuses verified rollout",flush=True)
                    continue
            part,motion=rollout_rows(native,dev,net)
            for rows,path in zip((part,motion),paths):
                save(rows,path,meta)
            print("score",seed,arm,action,len(part),len(motion),flush=True)


@torch.inference_mode()
def probe(native,data,seed,role,tag,amplitude):
    horizon=200
    cases=data.cases(horizon,role,seed)
    if role=="fit":
        first={}
        for row in cases:
            first.setdefault(row["file"],row)
        cases=list(first.values())
    heads={arm:model_for(native,seed,arm,tag=tag) for arm in (*ARMS,"field")}
    rows,geometry=[],[]
    with Runner(native,seed) as runner:
        for batch in groups(cases,BATCH):
            truth=data.load(batch,horizon)
            init=truth[:,:,:20].contiguous()
            h=init
            ctx=runner.prepare(init)
            repeated=init.repeat(len(STATES),1,1,1,1)
            branch_ctx=runner.prepare(repeated)
            n=len(batch)
            for t in range(0,horizon,20):
                raw,simple,correction=runner.issue(ctx,h,t,t in PULSES)
                nominal=(raw+correction).contiguous()
                if t in PULSES:
                    wave = correction-correction.mean(2,keepdim=True)
                    change = correction-simple
                    delta_wave = change-change.mean(2,keepdim=True)
                    dims = (1,2,3,4)
                    moments = torch.stack((wave.square().mean(dims),delta_wave.square().mean(dims),
                                           (wave*delta_wave).mean(dims)),1).cpu().tolist()
                    geometry.extend(dict(seed=seed,role=role,file=c["file"],condition=c["re"],origin=c["start"],t=t,
                                         own_power=u,relative_power=v,cross_dot=w)
                                    for c,(u,v,w) in zip(batch,moments))
                    histories=[nominal]
                    histories.extend(nominal+perturbation(nominal,raw,arm,sign,amplitude) for arm,sign in STATES[1:])
                    history=torch.cat(histories).contiguous()
                    b,_,_=runner.issue(branch_ctx,history,t+20,False)
                    f=runner.feature
                    raw_shift=b-b[:n].repeat(len(STATES),1,1,1,1)
                    child=truth[:,:,40+t:60+t].repeat(len(STATES),1,1,1,1)
                    for learner,(net,_) in heads.items():
                        a,c=net(branch_ctx[1],history,b,t+20,f)
                        correction=a+c
                        baseline=correction[:n].repeat(len(STATES),1,1,1,1)
                        delta=correction-baseline
                        field_shift=raw_shift+delta
                        error=(b+correction)-child
                        centered=error-error.mean(2,keepdim=True)
                        dims=(1,2,3,4)
                        cols=(error.square().mean(dims),centered.square().mean(dims),raw_shift.square().mean(dims),
                              field_shift.square().mean(dims),(-raw_shift*delta).mean(dims),
                              delta.square().mean(dims))
                        result=torch.stack(cols,1).reshape(len(STATES),n,len(cols)).cpu().tolist()
                        for (intervention,sign),values in zip(STATES,result):
                            for case,m in zip(batch,values):
                                rows.append(dict(seed=seed,role=role,learner=learner,file=case["file"],
                                    condition=case["re"],origin=case["start"],t=t,intervention=intervention,sign=sign,
                                    **dict(zip(("mse","within","native_response","released_response",
                                                "cancellation_dot","corrector_response"),m))))
                h=nominal
        expected=len(cases)*4*(horizon//20+len(PULSES)*len(STATES))
        assert runner.calls==expected
        return rows,geometry,dict(seed=seed,role=role,amplitude=amplitude,cases=len(cases),sample_calls=runner.calls,
                                  parent=runner.full_sha,matched_simple=runner.simple_sha,
                                  heads={k:v[1]["sha256"] for k,v in heads.items()})


def aggregate(rows,cols):
    return rows.groupby(["condition","file"])[cols].mean().groupby(level=0).mean()


def summarize(seeds,tag=TAG,learners=ARMS,loader=model_for):
    comparisons,detail,changes,budget=[],[],[],[]
    for seed in seeds:
        tables={}
        for arm in (*learners,"field","simple","parent"):
            _,meta=loader(None,seed,arm,tag=tag)
            if arm!="parent":
                budget.append(meta)
            actions=("normal","last") if arm in learners and meta["selected"]!=meta["steps"] else ("normal",)
            for action in actions:
                label=arm if action=="normal" else f"{arm}_last"
                expected=loader(None,seed,arm,action=="last",tag)[1]["sha256"] if action=="last" else meta["sha256"]
                tab=pd.read_csv(outpath(seed,arm,action,"parts",tag))
                assert len(tab)==144 and tab.batch_size.eq(BATCH).all() and tab.weight_sha256.eq(expected).all()
                tables[label]=tab
                for (lo,hi),g in tab.groupby(["lo","hi"]):
                    condition=aggregate(g,["mse","within","evolving","constant"])
                    for re,v in [("equal_Re",condition.mean()),*condition.iterrows()]:
                        detail.append(dict(seed=seed,arm=label,condition=re,lo=lo,hi=hi,**v.to_dict()))
                motion=pd.read_csv(outpath(seed,arm,action,"motion",tag))
                assert len(motion)==936 and motion.weight_sha256.eq(expected).all()
                for kind,g in motion[(motion.t>=20)&(motion.t<200)].groupby("kind"):
                    condition=aggregate(g,["mse","energy"])
                    for re,q in [("equal_Re",condition.mean()),*condition.iterrows()]:
                        changes.append(dict(seed=seed,arm=label,kind=kind,condition=re,mse=q.mse,energy=q.energy,
                                            explained_pct=100*(1-q.mse/q.energy)))
        for candidate in (*learners,*(f"{k}_last" for k in learners)):
            if candidate not in tables:
                continue
            for control in tables:
                if control==candidate:
                    continue
                t=tables[candidate].merge(tables[control],on=KEYS,suffixes=("","_ref"),validate="one_to_one")
                comparisons.append(t.assign(seed=seed,candidate=candidate,control=control))
    out=[]
    for comparison,rows in pd.concat(comparisons).groupby(["candidate","control","lo","hi"]):
        for seed in [*sorted(rows.seed.unique()),"combined"]:
            s=rows if seed=="combined" else rows[rows.seed.eq(seed)]
            means=s.groupby(["condition","file"])[["mse","mse_ref","within","within_ref"]].mean()
            q=means.assign(a=-means.mse,b=-means.mse_ref,field_energy=means.mse_ref)
            v=means.groupby(level=0).mean().mean()
            out.append(dict(zip(("candidate","control","lo","hi"),comparison),seed=seed,
                            within_pp=100*(v.within_ref-v.within)/v.mse_ref,**gain_difference(q,"a","b")))
    b=pd.DataFrame(budget)
    assert b.groupby("seed").calls.nunique().eq(1).all() and b.groupby("seed").schedule.nunique().eq(1).all()
    assert b.query('arm!="simple"').parameters.nunique()==1
    assert b[b.arm.isin(learners)].groupby("seed").exposures.nunique().eq(1).all()
    for key,rows in (("budget",b),("summary",detail),("changes",changes),("paired",out)):
        pd.DataFrame(rows).to_csv(R/f"{tag}_{key}.csv",index=False)
    print(pd.DataFrame(out).query('seed=="combined" and lo==21 and hi==200').round(5).to_string(index=False),flush=True)


def probe_summary(rows,tag=TAG,candidate="ordered",controls=("field","reversed"),directions=("ordered","reversed")):
    fields=["mse","within","native_response","released_response","cancellation_dot","corrector_response"]
    entries=[]
    indexed=pd.concat((rows.assign(pulse_at="all"),rows.assign(pulse_at=rows.t.astype(str))))
    for key,part in indexed.groupby(["seed","role","learner","intervention","pulse_at"]):
        s=aggregate(part,fields)
        for re,v in [("equal_Re",s.mean()),*s.iterrows()]:
            p=dict(zip(("seed","role","learner","intervention","pulse_at"),key),condition=re,**v.to_dict())
            if v.native_response>0:
                p["response_removed_pct"]=100*(1-v.released_response/v.native_response)
            entries.append(p)
    values=pd.DataFrame(entries)
    values.to_csv(R/f"{tag}_probe_summary.csv",index=False)
    results=[]
    for (role,kind,when),t in indexed.groupby(["role","intervention","pulse_at"]):
        for seed in [*sorted(t.seed.unique()),"combined"]:
            q=t if seed=="combined" else t[t.seed.eq(seed)]
            m=q.groupby(["condition","file","learner"]).mse.mean().unstack("learner")
            for control in controls:
                v=(-m).assign(field_energy=m[control])
                results.append(dict(seed=seed,role=role,intervention=kind,pulse_at=when,candidate=candidate,control=control,
                                    **gain_difference(v,candidate,control)))
    final=pd.DataFrame(results)
    final.to_csv(R/f"{tag}_probe_paired.csv",index=False)
    print(final.query('seed=="combined" and pulse_at=="all"').round(5).to_string(index=False),flush=True)

    contrasts=[]
    for (role,when),b in indexed.groupby(["role","pulse_at"]):
        for seed in [*sorted(b.seed.unique()),"combined"]:
            s = b if seed=="combined" else b[b.seed.eq(seed)]
            m = s.groupby(["condition","file","learner","intervention"]).mse.mean().unstack(["learner","intervention"])
            for arm in directions:
                candidate_response = m[candidate,arm]-m[candidate,"nominal"]
                for control in controls:
                    ref = m[control,"nominal"]
                    control_response = m[control,arm]-ref
                    f=pd.DataFrame(dict(gain=control_response-candidate_response,zero=0.,field_energy=ref))
                    contrasts.append(dict(seed=seed,role=role,pulse_at=when,intervention=arm,control=control,
                                          **gain_difference(f,"gain","zero")))
    q=pd.DataFrame(contrasts)
    q.to_csv(R/f"{tag}_probe_interaction.csv",index=False)
    print(q.query('seed=="combined" and pulse_at=="all"').round(5).to_string(index=False),flush=True)


def summarize_geometry(rows,tag):
    d=pd.DataFrame(rows)
    d.to_csv(R/f"{tag}_probe_geometry_files.csv.gz",index=False)
    output=[]
    for (seed,role),group in d.groupby(["seed","role"]):
        pooled=aggregate(group,["own_power","relative_power","cross_dot"])
        for re,x in [("equal_Re",pooled.mean()),*pooled.iterrows()]:
            cos=x.cross_dot/(x.own_power*x.relative_power)**.5
            output.append(dict(seed=seed,role=role,condition=re,cosine=cos,aligned_fraction=cos**2,**x.to_dict()))
    pd.DataFrame(output).to_csv(R/f"{tag}_probe_geometry.csv",index=False)


def runtime(native,dev,seed,tag=TAG,learners=ARMS,loader=model_for):
    heads={}
    for arm in (*learners,"field","simple","parent"):
        net,meta=loader(native,seed,arm,tag=tag)
        heads[arm]=(net,meta["sha256"],meta["size"])
    x=dev.load(dev.cases(200,"dev")[:1],0).contiguous()
    values=timing_rows(native,seed,heads,x)
    values.to_csv(R/f"{tag}_{seed}_runtime.csv",index=False)
    print(values.groupby("arm").median(numeric_only=True).round(5).to_string(),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("task",choices=("score","probe","summary","runtime"))
    a.add_argument("--seeds",nargs="+",type=int,default=(42,))
    a.add_argument("--source-calibrated",action="store_true")
    args=a.parse_args()
    tag,amplitude=protocol(args.source_calibrated)
    if args.task=="summary":
        summarize(args.seeds,tag)
        raise SystemExit
    native=Native()
    dev=Episodes("dipred","dev")
    if args.task=="probe":
        data,geometry,meta=[],[],[]
        for role in ("dev","fit"):
            collection=dev if role=="dev" else Episodes("dipred","fit")
            for seed in args.seeds:
                rows,directions,b=probe(native,collection,seed,role,tag,amplitude)
                data.extend(rows)
                geometry.extend(directions)
                meta.append(b)
        df=pd.DataFrame(data)
        df.to_csv(R/f"{tag}_probe_files.csv.gz",index=False)
        (R/f"{tag}_probe_budget.json").write_text(json.dumps(meta,indent=2)+"\n")
        probe_summary(df,tag)
        summarize_geometry(geometry,tag)
    else:
        for seed in args.seeds:
            {"score":score,"runtime":runtime}[args.task](native,dev,seed,tag)
