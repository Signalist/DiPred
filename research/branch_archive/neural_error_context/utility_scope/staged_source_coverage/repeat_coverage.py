"""Replicate the preregistered source change and refit matched input controls."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from assembled_packets import load_common
from audit_coverage import write
from build_relative_source import OUT as SOURCE
from causal_transport import OUT as PREVIOUS, fit
from context_data import SIGNED
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from fit_phase_order import conditions
from fit_shear_transfer import OUT as SCHEDULE
from kinematics_data import digest
from strict_motion import MOTION

from fit_coverage import ARMS, BASE, DIRECT, METADATA, OUT as INITIAL, SEED, SUBS, HERE, evaluate

OUT=HERE/"replicated"
CONTROL=HERE/"input_controls"
CONTROLS=("new_motion_context","new_reflected_phase")


def rank(frame):
    keys=["domain","file","rate"]
    group=frame.groupby(keys).origin
    pos=group.rank(method="dense")-1
    span=group.transform("nunique")-1
    return frame.assign(position=pos/span.clip(lower=1))


def rep_schedule(seed, out):
    trusted(SOURCE,"folds.csv.gz")
    old=pd.read_csv(SOURCE/"folds.csv.gz",low_memory=False)
    trusted(INITIAL,"selected_source.csv")
    new=pd.read_csv(INITIAL/"selected_source.csv",low_memory=False)
    group=json.loads((SUBS/"receipt.json").read_text())
    trusted(SCHEDULE/str(seed),"draws.csv.gz")
    reference=pd.read_csv(SCHEDULE/str(seed)/"draws.csv.gz").source_index.to_numpy().reshape(-1,8)
    old=rank(old)
    # Use all eligible same-file start times to retain seed-42 ranks even
    # when only a subset of the original's starts was used in that schedule.
    from fit_coverage import PREFLIGHT
    trusted(PREFLIGHT,"registered.csv.gz")
    full=rank(pd.read_csv(PREFLIGHT/"registered.csv.gz",low_memory=False).query("eligible and rate==1"))
    new["position"]=full.set_index("input_sha256").position.loc[new.input_sha256].to_numpy()
    new.index=np.arange(len(old),len(old)+len(new))
    history_pool=old.query('domain=="rayleigh_benard" and panel=="canonical" and rate==1')
    sims=group["new_domain_originals"]
    current=group["same_domain_originals"]
    a,b=(reference.copy(),reference.copy())
    log=[]
    for step,ix in enumerate(reference):
        r=old.iloc[ix]
        allowed=np.flatnonzero(r.domain.eq("rayleigh_benard")&r.panel.eq("canonical")&r.rate.eq(1))
        if not len(allowed):
            continue
        slot=int(allowed[step%len(allowed)])
        removed=int(ix[slot])
        depth=len(log)
        seen=set(r.file)
        order=current[depth%len(current):]+current[:depth%len(current)]
        file=next(v for v in order if v not in seen)
        x=history_pool[history_pool.file.eq(file)]
        y=new[new.file.eq(sims[depth%len(sims)])]
        assert len(x) and len(y)
        source=old.loc[removed,"position"]
        i=int((x.position-source).abs().idxmin())
        j=int((y.position-source).abs().idxmin())
        a[step,slot]=i
        b[step,slot]=j
        log.append(dict(step=step+1,slot=slot,original=removed,same_domain=i,new_domain=j,
                        original_file=old.loc[removed,"file"],same_domain_file=old.loc[i,"file"],new_domain_file=new.loc[j,"file"],
                        new_domain_geometry=new.loc[j,"domain"],original_position=float(source),
                        same_position=float(x.loc[i,"position"]),new_position=float(y.loc[j,"position"])))
    draws=dict(same_domain=a,new_domain=b)
    stack=pd.concat((old,new))
    for name,draw in draws.items():
        assert (draw!=reference).sum()==len(log) and np.max((draw!=reference).sum(1))==1
        assert all(len(set(stack.file.loc[ix]))==8 for ix in draw)
        audit=stack.loc[draw.flatten(),METADATA].reset_index(drop=True)
        audit["step"]=np.repeat(np.arange(1,len(draw)+1),8)
        audit["slot"]=np.tile(np.arange(8),len(draw))
        audit["changed"]=(draw!=reference).flatten()
        audit.to_csv(out/f"{name}_schedule.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(log).to_csv(out/"substitutions.csv",index=False)
    return reference,draws


def replicate(seeds,common):
    data,y,w,_,held,opened,stamp=common
    OUT.mkdir(exist_ok=True)
    for seed in seeds:
        d=OUT/str(seed)
        d.mkdir(exist_ok=True)
        original,draws=rep_schedule(seed,d)
        for draw in draws.values():
            assert torch.equal(w[draw],w[original])
        spec=d/"definition.json"
        write(spec,dict(code=digest(Path(__file__)),protocol=digest(HERE/"REPLICATION_PROTOCOL.md"),
                        source=stamp,seed=seed,substitutions=digest(d/"substitutions.csv"),
                        old_schedule=digest(SCHEDULE/str(seed)/"draws.csv.gz"),
                        schedule={j:digest(d/f"{j}_schedule.csv.gz") for j in ARMS}))
        frames,edges,models=[],[],{}
        for arm in ARMS:
            folder=d/arm
            fit(folder,data,y,w,draws[arm],DIRECT,seed,digest(spec))
            evaluate(arm,data,folder,held,opened,seed,frames,edges)
            models[arm]=digest(folder/"receipt.json")
            print(seed,arm,"complete",flush=True)
        evaluate("original",data,PREVIOUS/str(seed)/DIRECT,held,opened,seed,frames,edges)
        evaluate(BASE,data,None,held,opened,seed,frames,edges)
        pd.DataFrame(frames).to_csv(d/"physical_leads.csv.gz",index=False,compression=GZIP)
        pd.concat(edges,ignore_index=True).to_csv(d/"edges.csv.gz",index=False,compression=GZIP)
        save(d,code=digest(Path(__file__)),definition=digest(spec),seed=seed,updates=len(original)*len(ARMS),
             fits=models,new_native_denoises=0,new_confirmation_opened=0)


def motion(p):
    f=p.features
    q=f.phase
    a,b=(q.support[j].sinh()*q.scale for j in (SIGNED,MOTION))
    torch.testing.assert_close(a.norm(dim=1),b.norm(dim=1),rtol=2e-5,atol=3e-7)
    z=replace(q,support={**q.support,SIGNED:q.support[MOTION]})
    return replace(p,features=replace(f,phase=z))


def reflected(p):
    return conditions(p)[0]["paired_reflection"]


def controls(common):
    data,y,w,draw,held,opened,stamp=common
    CONTROL.mkdir(exist_ok=True)
    spec=CONTROL/"definition.json"
    write(spec,dict(code=digest(Path(__file__)),protocol=digest(HERE/"REPLICATION_PROTOCOL.md"),source=stamp,
                    draw=digest(INITIAL/"new_domain_schedule.csv.gz"),first_is_fixed=True))
    frames,e,models=[],[],{}
    for name,tr in zip(CONTROLS,(motion,reflected)):
        folder=CONTROL/name
        src=tr(data)
        fit(folder,src,y,w,draw["new_domain"],DIRECT,SEED,digest(spec))
        a=[(r,b,tr(p)) for r,b,p in held]
        b=[(r,q,tr(p)) for r,q,p in opened]
        evaluate(name,src,folder,a,b,SEED,frames,e)
        models[name]=digest(folder/"receipt.json")
        print(name,"complete",flush=True)
    pd.DataFrame(frames).to_csv(CONTROL/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(e,ignore_index=True).to_csv(CONTROL/"edges.csv.gz",index=False,compression=GZIP)
    save(CONTROL,code=digest(Path(__file__)),definition=digest(spec),updates=480*len(CONTROLS),fits=models,
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds",type=int,nargs="+",choices=(7,109),default=[7,109])
    cli.add_argument("--only-controls",action="store_true")
    args=cli.parse_args()
    setup()
    stack=load_common(INITIAL)
    if not args.only_controls:
        replicate(args.seeds,stack)
    controls(stack)
