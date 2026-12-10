"""Refit pure history at the same fine/coarse training clocks as ordered Native."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from audit_exact_originals import draws, interval
from causal_transport import fit
from episode_data import Support
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from history_basis import XOnlyCenter
from kinematics_data import digest
from prepare_initial_field import model_from
from score_phase import pairs

from fit_coverage import BASE, DIRECT, OUT as WIDE, SEED, STAGES, evaluate, union
from fit_training_clock import ACTUAL, OUT as CLOCK, ORDER, RATES, common_windows, cylinder_book
from fit_wide_history import FIRST, FIRST_NATIVE_TEST, HIST_BASE, OUT as WIDE_HISTORY, POINT, SCHEDULE
from fit_wide_history import already_calibrated, assemble, observed_inputs, pure_views
from issue_clock import load_clock
from repeat_coverage import OUT as FITTED
from repeat_inputs import saved_schedule
from score_coverage import METRICS
from score_replication import GROUPS, SEEDS, file_metrics, final_mean, load

HERE=Path(__file__).resolve().parent
OUT=HERE/"history_clock"
HISTORY_CLOCK={k:f"history_clock{k}" for k in RATES}
MEASURES=("mse","first","early5","late5","dynamic","mean_field","lag1","lag4")


def prepare():
    p,y,w,table,held,opened,stamp = assemble()
    rows,fields = load_clock()
    rows = rows.assign(panel="common_clock_source",domain="numerical_cylinder")
    h, e = XOnlyCenter(), Support()
    assert h.issue.native is None
    views=pure_views(rows,observed_inputs(fields["x"],h,e),SCHEDULE/str(SEED))
    root=FIRST_NATIVE_TEST/str(SEED)/"history_only"
    first=model_from(root,views[-2].shape[1])
    trusted(FIRST,"scalar_profile.csv")
    coeff=pd.read_csv(FIRST/"scalar_profile.csv").coefficient.to_numpy()
    packet=union(p,already_calibrated(views,first,coeff))
    target=torch.cat((y,fields["y"].cuda()),dim=0)
    extra=table[table.panel.eq("additional_source") & table.domain.eq("numerical_cylinder")]
    assert len(extra)==16 and all(w[extra.index.to_numpy()]==w[extra.index[0]])
    weight=torch.cat((w,w[extra.index[0]].expand(len(rows))))
    return packet,target,weight,table,rows,held,opened,stamp


def schedules(seed, table, paired, weights, output):
    parent=WIDE if seed==SEED else FITTED/str(seed)
    if seed==SEED:
        name="new_domain_schedule.csv.gz"
        trusted(parent,name)
        allowed=["file","input_sha256","rate","origin","panel"]
        current=pd.read_csv(parent/name,usecols=allowed)
        known=table.reset_index().set_index(allowed)["index"]
        original=known.loc[pd.MultiIndex.from_frame(current[allowed])].to_numpy().reshape(-1,8)
        sha=digest(parent/name)
    else:
        original, sha=saved_schedule(parent,table)
    clock=CLOCK/str(seed)
    trusted(clock,"substitutions.csv")
    source=pd.read_csv(clock/"substitutions.csv")
    i,j=source.step.to_numpy()-1,source.slot.to_numpy()
    selected=table.iloc[original[i,j]]
    assert np.array_equal(selected.input_sha256,source.input_sha256)
    start=len(table)
    copies={}
    for k in RATES:
        key=paired[paired.rate.eq(k)].reset_index().set_index(["file","raw_boundary"])
        pick=key.loc[pd.MultiIndex.from_arrays((source.file,source[f"rate{k}_raw_boundary"])),"index"].to_numpy()
        assert np.array_equal(paired.input_sha256.iloc[pick],source[f"rate{k}_input_sha256"])
        assert np.array_equal(paired.target_sha256.iloc[pick],source[f"rate{k}_target_sha256"])
        draw=original.copy()
        draw[i,j]=start+pick
        assert torch.equal(weights[original],weights[draw])
        assert np.count_nonzero(original!=draw)==len(source)
        copies[k]=draw
    source.to_csv(output/"substitutions.csv",index=False)
    return copies,sha,digest(clock/"substitutions.csv")


def run(seed, data):
    packet,y,w,table,paired,held,opened,stamp=data
    out=OUT/str(seed)
    out.mkdir(exist_ok=True)
    schedule,original,physical=schedules(seed,table,paired,w,out)
    definition=out/"definition.json"
    write(definition,dict(code=digest(Path(__file__)),protocol=digest(HERE/"CLOCK_HISTORY_PROTOCOL.md"),
                          source=stamp,wide_draw=original,source_clock_schedule=physical,
                          seed=seed,native_inputs=False,updates=960))
    frames,edges,common_models,fits=[],[],[],{}
    book=cylinder_book(opened)
    for rate,name in HISTORY_CLOCK.items():
        head=out/name
        fit(head,packet,y,w,schedule[rate],DIRECT,seed,digest(definition))
        evaluate(name,packet,head,held,opened,seed,frames,edges)
        for stage in STAGES:
            common_windows(book,head,name,seed,stage,common_models)
        fits[name]=digest(head/"receipt.json")
        print(seed,name,"complete",flush=True)
    for stage in STAGES:
        common_windows(book,None,HIST_BASE,seed,stage,common_models)
        common_windows(book,WIDE_HISTORY/str(seed)/"causal_direct",POINT,seed,stage,common_models)
    pd.DataFrame(frames).to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(edges,ignore_index=True).to_csv(out/"edges.csv.gz",index=False,compression=GZIP)
    pd.concat(common_models,ignore_index=True).to_csv(out/"common_physical_leads.csv.gz",index=False,compression=GZIP)
    save(out,definition=digest(definition),fits=fits,updates=960,seed=seed,
         new_native_denoises=0,new_confirmation_opened=0)


COMPARE=[(ORDER[2],ORDER[1]),(HISTORY_CLOCK[2],HISTORY_CLOCK[1]),(ORDER[1],HISTORY_CLOCK[1]),
         (ORDER[2],HISTORY_CLOCK[2]),(ORDER[2],HIST_BASE),(ORDER[2],ACTUAL),(ORDER[2],BASE),
         (HISTORY_CLOCK[2],HIST_BASE),(HISTORY_CLOCK[2],POINT),(ACTUAL,POINT),(BASE,HIST_BASE)]


def compare(data, labels, metrics, name):
    rng, draws_by_n, records, interactions=np.random.default_rng(883012),{},{},[]
    for key,p in data.groupby(labels):
        by={arm:v.set_index("file").sort_index() for arm,v in p.groupby("arm")}
        for a,b in COMPARE:
            if a not in by or b not in by:
                continue
            A,B=by[a],by[b]
            assert A.index.equals(B.index)
            for m in metrics:
                value=pairs(A,B,m,rng)
                if not value:
                    continue
                n=len(A)
                if 3<=n<=10 and key[-1]=="mean_seed":
                    if n not in draws_by_n:
                        draws_by_n[n]=draws(n)
                    value["group_lo"],value["group_hi"]=interval(A[m].to_numpy(),B[m].to_numpy(),*draws_by_n[n])
                records.setdefault(key,[]).append(dict(zip(labels,key),arm=a,reference=b,metric=m,**value))
        for m in metrics:
            f,g,h,j=(by[a][m].to_numpy() for a in (ORDER[1],ORDER[2],HISTORY_CLOCK[1],HISTORY_CLOCK[2]))
            # The differential effect uses the Native fine-training error as its denominator.
            net=(f-g)-(h-j)
            denom=f.mean()
            if denom<=1e-15:
                continue
            low=high=np.nan
            if key[-1]=="mean_seed" and 3<=len(net)<=10:
                n=len(net)
                if n not in draws_by_n:
                    draws_by_n[n]=draws(n)
                low,high=interval(f-net,f,*draws_by_n[n])
            interactions.append(dict(zip(labels,key),metric=m,files=len(f),raw_mse_difference=net.mean(),
                                     incremental_coarse_gain_pct=100*net.mean()/denom,group_lo=low,group_hi=high))
    contrasts=pd.DataFrame([v for group in records.values() for v in group])
    contrasts.to_csv(OUT/f"{name}_paired.csv",index=False)
    pd.DataFrame(interactions).to_csv(OUT/f"{name}_interaction.csv",index=False)
    return contrasts


def summary(seeds):
    raw, shared=[],[]
    keep=(ACTUAL,BASE,HIST_BASE,POINT,*ORDER.values(),*HISTORY_CLOCK.values())
    for seed in seeds:
        clk=CLOCK/str(seed)
        hist=OUT/str(seed)
        for r in (clk,hist):
            trusted(r,"common_physical_leads.csv.gz")
            shared.append(pd.read_csv(r/"common_physical_leads.csv.gz"))
        wide=WIDE if seed==SEED else FITTED/str(seed)
        for folder in (clk,hist,WIDE_HISTORY/str(seed),wide):
            f=load(folder)
            raw.append(f[f.arm.isin(keep)])
    rows=pd.concat(raw,ignore_index=True)
    files=file_metrics(rows)
    combined=pd.concat((files.assign(seed=lambda v:v.seed.astype(str)),final_mean(files,seeds)),ignore_index=True)
    combined.to_csv(OUT/"files.csv.gz",index=False,compression=GZIP)
    combined.groupby([*GROUPS[:5],"seed"])[METRICS].mean().reset_index().to_csv(OUT/"absolute.csv",index=False)
    values=compare(combined,[*GROUPS[:4],"seed"],MEASURES,"full")
    shared=pd.concat(shared,ignore_index=True).query("arm in @keep")
    m=["mse","common_lag","common_dynamic","common_mean_field"]
    keys=["checkpoint","rate","arm","file"]
    by=shared.groupby([*keys,"seed"])[m].mean().reset_index()
    avg=by.groupby(keys)[m].mean().reset_index().assign(seed="mean_seed")
    qq=pd.concat((by.assign(seed=lambda v:v.seed.astype(str)),avg),ignore_index=True)
    qq.to_csv(OUT/"common_files.csv",index=False)
    compare(qq,["checkpoint","rate","seed"],m,"common")
    save(OUT,code=digest(Path(__file__)),seeds=list(seeds),updates=960*len(seeds),
         fits={str(j):digest(OUT/str(j)/"receipt.json") for j in seeds},
         new_native_denoises=0,new_confirmation_opened=0)
    print(values.query('domain=="numerical_cylinder" and checkpoint==480 and seed=="mean_seed" and metric=="mse"')[
          ["rate","arm","reference","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--seeds",type=int,choices=SEEDS,nargs="+",default=list(SEEDS))
    a.add_argument("--score-only",action="store_true")
    opts=a.parse_args()
    seeds=tuple(dict.fromkeys(opts.seeds))
    if not opts.score_only:
        setup()
        torch.manual_seed(SEED)
        OUT.mkdir(exist_ok=True)
        stack=prepare()
        for seed in seeds:
            run(seed,stack)
    summary(seeds)
