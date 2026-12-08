"""Substitute equal-budget measured examples under frozen numerical releases."""

import argparse
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from audit_mixed_piv_data import OUT as AUDIT
from budget_split_state import OUT as RENAMED_BUDGET
from fit_blend import SEEDS, draws
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, save, trusted
from fit_split_state import BASE, fit, predict, prepare
from issue_anchor import data
from kinematics_data import digest
from long_state_budget import OUT as NUMERIC
from piv_bridge import HERE, SPLITS, loaded_bridge
from split_state_data import FROZEN, PRIOR, assemble

OUT=HERE/"fits"
ARCHITECTURES=("parallel_native","one_native")
DOSES=("half","full")
STEPS=(480,960,1440)
CONTROLLED="numerical_controlled_cylinder"


def subset(p,idx):
    return type(p)(**{f.name:getattr(p,f.name)[idx] for f in fields(p)})


def union(a,b):
    return type(a)(**{f.name:torch.cat((getattr(a,f.name),getattr(b,f.name))) for f in fields(a)})


def dosage(numeric,mr,eligible,base,seed):
    rng=np.random.default_rng(seed+548)
    chosen=mr.iloc[eligible]
    maps={}
    for rate,c in chosen.groupby("rate"):
        maps[int(rate)]={int(g):{f: q.index.to_numpy() for f,q in panel.groupby("file")}
                        for g,panel in c.groupby("group")}
    assert set(maps)=={1,2}
    obj=numeric.iloc[base[:,:2].ravel()]
    assert obj.domain.eq(CONTROLLED).all()
    clocks=obj.rate.to_numpy().reshape(-1,2)
    donors=np.empty_like(clocks)
    for step,pair in enumerate(clocks):
        previous=None
        for position,rate in enumerate(pair):
            bank=maps[rate]
            g=rng.choice(list(bank))
            paths=sorted(set(bank[g])-{previous})
            previous=rng.choice(paths)
            donors[step,position]=rng.choice(bank[g][previous])
    assert np.array_equal(mr.rate.iloc[donors.ravel()].to_numpy().reshape(-1,2),clocks)
    assert (mr.file.iloc[donors[:,0]].to_numpy()!=mr.file.iloc[donors[:,1]].to_numpy()).all()
    d0,d1=base.copy(),base.copy()
    step=np.arange(len(base))
    col=step%2
    d0[step,col]=donors[step,col]+len(numeric)
    d1[:,:2]=donors+len(numeric)
    return {"half":d0,"full":d1},donors


def weights(m,p,y,allowed):
    case=m.iloc[allowed].assign(risk=(p.centre[allowed]-y[allowed]).square().mean((1,2,3,4)).cpu().numpy())
    value=float(case.groupby("file").risk.mean().mean())
    assert np.isfinite(value) and value>0
    return y.new_full((len(m),),value),value


def numeric_model(seed,tag,arm):
    a=RENAMED_BUDGET if seed==FROZEN and arm=="parallel_native" else NUMERIC
    return a/str(seed)/str(tag)/arm


def base_meta(m):
    return m.assign(phase="already_opened_measured",stratum="physical_piv")


def records(meta,p,y,seed,tag,directory,scenario,suites,references=()):
    output=[]
    for step in STEPS:
        output_rows(output,meta,BASE,step,seed,p.centre.cpu(),y.cpu(),p.centre.cpu())
        for arm,v in references:
            output_rows(output,meta,arm,step,seed,v.cpu(),y.cpu(),p.centre.cpu())
        for family in ARCHITECTURES:
            old=numeric_model(seed,tag,family)/f"step{step}.pt"
            ref,_,_=predict(p,family,old)
            output_rows(output,meta,"numeric_"+family,step,seed,ref.cpu(),y.cpu(),p.centre.cpu())
            for a in suites:
                fit_path=directory/a/family/f"step{step}.pt"
                v,_,_=predict(p,family,fit_path)
                output_rows(output,meta,a+"_"+family,step,seed,v.cpu(),y.cpu(),p.centre.cpu())
    table=pd.DataFrame(output)
    assert table.groupby(["domain","panel","file","rate","origin","checkpoint","arm"]).lead.nunique().eq(20).all()
    path=directory/scenario
    path.mkdir(exist_ok=True)
    table.to_csv(path/"physical_leads.csv.gz",index=False,compression=GZIP)
    save(path,scope=scenario,seed=seed,held_windows=len(meta),
         new_native_denoises=0,new_confirmation_opened=0)
    print(seed,tag,scenario,"scored",len(meta),flush=True)


def run(rows,raw,stamp,seed,tag,suites):
    check=trusted(AUDIT,"groups.json")
    p,y,w,nrisk,fit_ids,views,parents=prepare(rows,raw,stamp,tag)
    pr,pp,py,piv_refs,receipt=loaded_bridge(tag)
    held=() if tag=="deployment" else SPLITS[tag]
    admissible=np.flatnonzero(pr.panel.eq("source_new") & ~pr.group.isin(held))
    assert len(admissible) and set(pr.group.iloc[admissible]).isdisjoint(held)
    seed_set=(seed,seed+159,seed+160)
    original=np.concatenate([draws(rows,fit_ids,s) for s in seed_set])
    budget,measured=dosage(rows,pr,admissible,original,seed)
    assert not rows.fold.iloc[original.ravel()].eq(tag).any()
    prior_schedule=PRIOR/str(seed)/str(tag)
    trusted(prior_schedule,"draws.csv.gz")
    assert np.array_equal(original[:480],pd.read_csv(prior_schedule/"draws.csv.gz").source_index.to_numpy().reshape(-1,8))
    mw,loss=weights(pr,pp,py,admissible)
    path=OUT/str(seed)/str(tag)
    path.mkdir(exist_ok=True,parents=True)
    rho=pd.DataFrame(dict(step=np.arange(1,len(original)+1),numeric_i=original[:,0],numeric_j=original[:,1],
                          measured_i=measured[:,0],measured_j=measured[:,1],rate_i=pr.rate.iloc[measured[:,0]].to_numpy(),
                          rate_j=pr.rate.iloc[measured[:,1]].to_numpy()))
    rho.to_csv(path/"substitutions.csv.gz",index=False,compression=GZIP)
    program=path/"definition.json"
    write(program,dict(code=digest(Path(__file__)),protocol=digest(HERE/"PROTOCOL.md"),seed=seed,fold=tag,source=stamp,
                       numeric=parents,measured=receipt,norms=dict(numeric=nrisk,measured=loss),held_groups=list(held),
                       audit=digest(AUDIT/"receipt.json"),matched_schedule=digest(path/"substitutions.csv.gz"),
                       mixed_allowed_originals=int(pr.file.iloc[admissible].nunique()),suites=list(suites),
                       numeric_seeds=list(seed_set),original_baseline=digest(NUMERIC/str(seed)/str(tag)/"receipt.json")))
    identity=digest(program)
    full=union(p,pp)
    target=torch.cat((y,py))
    scale=torch.cat((w,mw))
    for ratio in suites:
        for family in ARCHITECTURES:
            fit(full,target,scale,budget[ratio],path/ratio/family,family,seed,identity,checkpoints=STEPS)
            print(seed,tag,ratio,family,"fitted",flush=True)
    del full,target,scale
    for scope,r,x,anchor,ids,parent in views:
        if scope=="source_balanced":
            continue
        a=stamp if scope.startswith("source") else data(scope)[2]
        other,_=assemble(r,x,anchor,ids,a,tag,scope)
        records(r.iloc[ids],other,x["y"][ids],seed,tag,path,scope,suites)
    if tag!="deployment":
        panel="measured_expanded" if tag==3 else "measured_original"
        s=np.flatnonzero(pr.panel.eq(panel)&pr.group.isin(held))
        assert len(s) and set(pr.file.iloc[s]).isdisjoint(pr.file.iloc[admissible])
        panel_index=pr.index[pr.panel.eq(panel)].to_numpy()
        pick=np.searchsorted(panel_index,s)
        assert np.array_equal(panel_index[pick],s)
        refs=[(k,v[pick]) for k,v in piv_refs[panel].items()]
        records(base_meta(pr.iloc[s]),subset(pp,s),py[s],seed,tag,path,panel,suites,refs)
    save(path,definition=identity,seed=seed,fold=tag,selected_studies=list(suites),updates=len(original)*len(suites)*2,
         measured_replacements={"half":len(original),"full":len(original)*2},new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--seed",type=int,choices=SEEDS,default=42)
    arg.add_argument("--folds",nargs="+",type=int,choices=range(4),default=list(range(4)))
    arg.add_argument("--dose",choices=DOSES,nargs="+",default=list(DOSES))
    arg.add_argument("--deploy",action="store_true")
    opts=arg.parse_args()
    setup()
    r,x,s=data("source")
    for tag in ("deployment",) if opts.deploy else opts.folds:
        run(r,x,s,opts.seed,tag,tuple(dict.fromkeys(opts.dose)))
