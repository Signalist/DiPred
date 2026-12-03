"""Score learned continuous displacements on autonomous and controlled forecasts."""
import argparse
import json

import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .closure_deformation import PULSES, physical_change, render
from .closure_deformation_train import ARMS, LEARNERS, R, TAG, model_for
from .conditional_window_corrector import plan_for
from .conditional_window_score import rollout_rows
from .data import Episodes, groups
from .history_perturbation_score import aggregate, outpath, runtime, score, summarize
from .local_pulse_credit import FRAMES, Trajectory
from .matched_full_score import KEYS
from .multiscale_residual_score import NativeOnly
from .output_residual_score import save
from .parent_innovation_denoising_score import gain_difference
from .six_window_feedback import LEADS

BATCH=4
MODES=("fitted","flat","opposite","symmetric","reverse_time","constant_time")


def one_unadjusted(native,dev):
    path=R/f"{TAG}_no_corrector_parts.csv.gz"
    checksum=sha(CHECKPOINT)
    if not path.is_file():
        outputs,_=rollout_rows(native,dev,NativeOnly())
        save(outputs,path,dict(sha256=checksum))
    d=pd.read_csv(path)
    assert len(d)==144 and d.weight_sha256.eq(checksum).all() and d.batch_size.eq(BATCH).all()
    return d


def main_comparison(native,dev,seeds):
    ref=one_unadjusted(native,dev)
    report=[]
    for seed in seeds:
        joined=ref[KEYS+["mse"]].rename(columns={"mse":"no_corrector"})
        for arm in (*ARMS,"simple","parent"):
            p=outpath(seed,arm,"normal","parts",TAG)
            d=pd.read_csv(p)
            assert len(d)==144 and d.weight_sha256.eq(model_for(native,seed,arm)[1]["sha256"]).all()
            joined=joined.merge(d[KEYS+["mse"]].rename(columns={"mse":arm}),on=KEYS,validate="one_to_one")
        for (lo,hi),d in joined.groupby(["lo","hi"]):
            m=aggregate(d,["no_corrector","simple",*ARMS,"parent"])
            for c,x in [("equal_Re",m.mean()),*m.iterrows()]:
                report.append(dict(seed=seed,lo=lo,hi=hi,condition=c,**x.to_dict()))
    pd.DataFrame(report).to_csv(R/f"{TAG}_primary_groups.csv",index=False)


def fixed_checkpoint(native,dev,seeds):
    results=[]
    for seed in seeds:
        choices={}
        for arm in (*ARMS,"simple"):
            _,selected=model_for(native,seed,arm)
            last,meta=model_for(native,seed,arm,True)
            if selected["selected"]==meta["steps"]:
                path=outpath(seed,arm,"normal","parts",TAG)
                expected=selected["sha256"]
            else:
                path=outpath(seed,arm,"last","parts",TAG)
                expected=meta["sha256"]
                if not path.is_file():
                    rows,_=rollout_rows(native,dev,last)
                    save(rows,path,meta)
            data=pd.read_csv(path)
            assert len(data)==144 and data.weight_sha256.eq(expected).all() and data.batch_size.eq(BATCH).all()
            choices[arm]=data.groupby(["condition","file","lo","hi"]).mse.mean()
        for (lo,hi),d in pd.DataFrame(choices).groupby(level=["lo","hi"]):
            for c in ("shared","field","simple"):
                z=(-d).assign(field_energy=d[c])
                results.append(dict(seed=seed,lo=lo,hi=hi,arm="geometry",control=c,**gain_difference(z,"geometry",c)))
    pd.DataFrame(results).to_csv(R/f"{TAG}_fixed_paired.csv",index=False)


def relabel(base,tools):
    output={mode:render(base,tools,mode) for mode in MODES[:-1]}
    magnitude=tools["position"].mean(2,keepdim=True).expand_as(tools["position"])
    output["constant_time"]=render(base,{**tools,"position":magnitude})
    return output


def metrics(proposal, truth, base):
    error=proposal-truth
    diff=error[:,:,4:]-error[:,:,:-4]
    shape=(1,2,3,4)
    rms=(proposal-base).square().mean(shape)
    return torch.stack((error.square().mean(shape),diff.square().mean(shape),rms),dim=1)


@torch.inference_mode()
def probe(native,seed,data,role):
    model,digest=model_for(native,seed,"geometry",True)
    rows, rms=[],[]
    if role=="fit":
        batches=[(i,b,burn,(burn+LEADS)*FRAMES) for i,(b,burn) in enumerate(plan_for(data,seed)[:16])]
    else:
        batches=[(i,b,0,200) for i,b in enumerate(groups(data.cases(200,"dev"),BATCH))]
    extra=0
    with Trajectory(native) as trace:
        for i,batch,burn,horizon in batches:
            seq=data.load(batch,horizon)
            h=seq[:,:,:FRAMES].contiguous()
            ctx=model.prepare(h)
            context=model.prepare(h.repeat(len(MODES),1,1,1,1)) if role=="dev" else None
            keys=[dict(seed=seed,role=role,file=r["file"],condition=r["re"],origin=r["start"],batch=i) for r in batch]
            for t in range(0,horizon,FRAMES):
                trace.stages.clear()
                raw,a,b=model.core.issue(native,ctx[0],h,t)
                assert trace.stages==[99,66,33,0]
                issued,tools=model.produce(ctx,h,raw,a,b)
                versions={mode:(raw+a+(b+(v-issued))).contiguous()
                          for mode,v in relabel(issued,tools).items()}
                if t>=burn*FRAMES:
                    endpoint=seq[:,:,t+FRAMES:t+2*FRAMES]
                    shift=tools["position"]
                    power=shift.square().sum(1).mean((1,2,3))
                    variation=(shift-shift.mean(2,keepdim=True)).square().sum(1).mean((1,2,3))
                    vals=torch.stack((power,variation,tools["amplitude"].square().mean((1,2,3,4))),dim=1)
                    for key,v in zip(keys,vals.tolist()):
                        rms.append(dict(**key,t=t,shift_msq=v[0],varying_msq=v[1],gain_msq=v[2]))
                    for mode,out in versions.items():
                        for key,v in zip(keys,metrics(out,endpoint,versions["fitted"]).tolist()):
                            rows.append(dict(**key,t=t,scope="current",mode=mode,
                                             mse=v[0],four_frame_mse=v[1],pulse_response=v[2]))
                    if role=="dev" and t in PULSES:
                        stack=torch.cat([versions[m] for m in MODES]).contiguous()
                        next_field,_=trace.issue(model,context,stack,t+FRAMES)
                        extra+=4*len(stack)
                        y=seq[:,:,t+2*FRAMES:t+3*FRAMES]
                        next_parts=next_field.split(len(batch))
                        for mode,target in zip(MODES,next_parts):
                            info=metrics(target,y,next_parts[0]).tolist()
                            boundary=physical_change(versions[mode],target,endpoint,y).tolist()
                            for key,v,z in zip(keys,info,boundary):
                                rows.append(dict(**key,t=t,scope="next",mode=mode,mse=v[0],
                                                 four_frame_mse=v[1],pulse_response=v[2],boundary=z))
                h=versions["fitted"]
        native_calls=sum(len(batch)*4*(horizon//FRAMES) for _,batch,_,horizon in batches)
        assert trace.calls==native_calls+extra
        assert extra==(sum(len(b)*4*len(MODES)*len(PULSES) for _,b,_,_ in batches) if role=="dev" else 0)
    return rows,rms,dict(seed=seed,role=role,normal_calls=native_calls,pulse_calls=extra,
                         checkpoint=digest["sha256"],batches=len(batches))


def summarize_probe(rows,rms):
    paired,states=[],[]
    for (seed,role,scope),d in rows.groupby(["seed","role","scope"]):
        columns=["mse","four_frame_mse"]+(["boundary"] if scope=="next" else [])
        if role=="dev":
            d=d[d.t>=20]
        for metric in columns:
            wide=d.groupby(["condition","file","mode"])[metric].mean().unstack("mode")
            for control in MODES[1:]:
                f=(-wide).assign(field_energy=wide[control])
                paired.append(dict(seed=seed,role=role,scope=scope,metric=metric,candidate="fitted",control=control,
                                   **gain_difference(f,"fitted",control)))
    for (seed,role),d in rms.groupby(["seed","role"]):
        if role=="dev":
            d=d[d.t>=20]
        values=aggregate(d,["shift_msq","varying_msq","gain_msq"])
        for c,v in [("equal_Re",values.mean()),*values.iterrows()]:
            states.append(dict(seed=seed,role=role,condition=c,shift_rms=v.shift_msq**.5,
                               varying_rms=v.varying_msq**.5,gain_rms=v.gain_msq**.5))
    p=pd.DataFrame(paired)
    p.to_csv(R/f"{TAG}_probe_paired.csv",index=False)
    pd.DataFrame(states).to_csv(R/f"{TAG}_rms_summary.csv",index=False)
    print(p.query('role=="dev" and metric=="mse"').round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("score","summary","probe","runtime"))
    p.add_argument("--seeds",type=int,nargs="+",default=(42,))
    args=p.parse_args()
    if args.task=="summary":
        summarize(args.seeds,TAG,LEARNERS,model_for)
        raise SystemExit
    native=Native()
    dev=Episodes("dipred","dev")
    if args.task=="score":
        for seed in args.seeds:
            score(native,dev,seed,TAG,LEARNERS,model_for)
        main_comparison(native,dev,args.seeds)
        fixed_checkpoint(native,dev,args.seeds)
    elif args.task=="runtime":
        for seed in args.seeds:
            runtime(native,dev,seed,TAG,LEARNERS,model_for)
    else:
        source=Episodes("dipred","fit")
        out,rms,budget=[],[],[]
        for seed in args.seeds:
            for role,data in (("fit",source),("dev",dev)):
                d,s,m=probe(native,seed,data,role)
                out.extend(d)
                rms.extend(s)
                budget.append(m)
        s=pd.DataFrame(rms)
        d=pd.DataFrame(out)
        d.to_csv(R/f"{TAG}_probe_files.csv.gz",index=False)
        s.to_csv(R/f"{TAG}_rms_files.csv.gz",index=False)
        (R/f"{TAG}_probe_budget.json").write_text(json.dumps(budget,indent=2)+"\n")
        summarize_probe(d,s)
