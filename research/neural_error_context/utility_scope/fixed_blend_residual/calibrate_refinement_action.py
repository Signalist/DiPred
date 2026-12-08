"""Audit whether scale alone explains the known early-lead failure."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fit_dynamic import setup
from fit_phase import GZIP,output_rows,save,trusted
from score_blend import KEYS,read
from score_mixed_piv import group_intervals,scope_folds
from score_split_state import BASE as COMPARISON_BASE,book,comparisons

from calibration_data import SERIES,held_archive,held_fold,source_fold
from fit_field_refinement import BASE
from ridge_field_refinement import METHOD,OUT as RIDGE,choose,forecast,moments
from stage_refinement_fields import HERE,filestamp

OUT=HERE/"scale_diagnostic"
RULES=("uniform_scale","two_band_scale")


def terms(ref,actual,move):
    dims=(1,3,4)
    return ((actual-ref)*move).mean(dims),move.square().mean(dims),(actual-ref).square().mean(dims)


def scale(dot,energy):
    return (dot/energy.clamp_min(1e-20)).clamp(0.,1.)


def shelf(x,y,meta):
    a=meta[["group","file","rate","origin"]]
    power,match=[],[]
    for r,j in ((slice(0,5),"early"),(slice(5,None),"late"),(slice(None),"full")):
        power.append((j,y[:,r].mean(1).cpu().numpy()))
        match.append((j,x[:,r].mean(1).cpu().numpy()))
    return a.assign(**{f"power_{k}":v for k,v in power},**{f"dot_{k}":v for k,v in match})


@torch.inference_mode()
def fold(seed,j,held):
    source,whole,truth,_=source_fold(j,seed)
    stats=moments(whole,truth,source)
    vols=[]
    for q,block in source.groupby("group"):
        rest={k:v for k,v in stats.items() if v["group"]!=q}
        w,alpha,_=choose(rest)
        v=forecast(whole,w)-whole.mean
        d,e,_=terms(whole.mean,truth,v)
        ii=block.index.to_numpy()
        vols.append(shelf(d[ii],e[ii],source.iloc[ii]).assign(inner_penalty=alpha,excluded_group=q))
    calibration=pd.concat(vols,ignore_index=True)
    keys=[f"{f}_{k}" for f in ("dot","power") for k in ("early","late","full")]
    av=calibration.groupby("file")[keys].mean().mean()
    factors={a:float(np.clip(av[f"dot_{a}"]/max(av[f"power_{a}"],1e-20),0,1)) for a in ("early","late","full")}
    raw_path=RIDGE/str(seed)/str(j)
    trusted(raw_path,"fit.pt")
    w=torch.load(raw_path/"fit.pt",map_location="cpu",weights_only=True)["coefficient"].cuda()
    scope,meta,p,y,_=held_fold(j,seed,held)
    point=forecast(p,w)
    delta=point-p.mean
    target=y.cuda()
    coeff=point.new_tensor([factors["early"]]*5+[factors["late"]]*15).view(1,1,20,1,1)
    values=[]
    for name,z in ((RULES[0],delta*factors["full"]),(RULES[1],delta*coeff)):
        output_rows(values,meta,name,144,seed,(p.mean+z).cpu(),y.cpu(),p.mean.cpu())
    d,e,r=terms(p.mean,target,delta)
    by_frame=scale(d,e)
    one=scale(d.mean(1,keepdim=True),e.mean(1,keepdim=True))
    key=["group","file","rate","input_sha256"]
    oracle=meta[key].assign(seed=seed,scope=scope,
                            fixed_half=r.mean(1).cpu().numpy(),unscaled=(r-2*d+e).mean(1).cpu().numpy(),
                            window_oracle=(r-2*one*d+one.square()*e).mean(1).cpu().numpy(),
                            lead_oracle=(r-2*by_frame*d+by_frame.square()*e).mean(1).cpu().numpy())
    out=OUT/str(seed)/str(j)
    out.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(values).to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    calibration.to_csv(out/"source_group_oof.csv",index=False)
    oracle.to_csv(out/"offline_bounds.csv",index=False)
    save(out,scope=scope,seed=seed,fold=j,scale_coefficients=factors,nested_source_penalty=True,
         old_model=filestamp(raw_path/"receipt.json"),code=filestamp(Path(__file__)),
         new_native_denoises=0,new_confirmation_opened=0)
    print(seed,j,factors,flush=True)


def score(seeds):
    for scope in SERIES:
        batch,lim=[],[]
        for seed in seeds:
            for j in scope_folds(scope):
                path=OUT/str(seed)/str(j)
                batch.append(read(path,"physical_leads.csv.gz"))
                lim.append(read(path,"offline_bounds.csv"))
                batch.append(read(RIDGE/str(seed)/str(j)/scope,"physical_leads.csv.gz"))
                from fit_field_refinement import OUT as N
                ordinary=read(N/str(seed)/str(j)/scope,"physical_leads.csv.gz")
                batch.append(ordinary[ordinary.checkpoint.eq(144)&ordinary.arm.isin((BASE,COMPARISON_BASE))])
        combined=pd.concat(batch,ignore_index=True)
        f=book(combined,seeds)
        older=pd.DataFrame(columns=KEYS)
        table=comparisons(f,older,checks={v:(BASE,METHOD) for v in RULES})
        intervals=group_intervals(table,f,older,combined)
        out=OUT/"scores"/scope
        out.mkdir(exist_ok=True,parents=True)
        intervals.to_csv(out/"paired.csv",index=False)
        limits=pd.concat(lim,ignore_index=True)
        keys=["fixed_half","unscaled","window_oracle","lead_oracle"]
        d=limits.groupby(["file","seed"])[keys].mean().groupby(level=0).mean().mean()
        summary=pd.DataFrame(dict(method=d.index,mse=d.values,gain_pct=(100*(1-d/d.fixed_half)).values))
        summary.to_csv(out/"oracle_scope.csv",index=False)
        save(out,scope=scope,seeds=list(seeds),code=filestamp(Path(__file__)),new_native_denoises=0,new_confirmation_opened=0)
        print(scope,flush=True)
        print(intervals.query('rate=="pooled" and seed=="mean_seed" and metric in ["mse","first"]')[
            ["arm","reference","metric","effect_pct","reynolds_lo","reynolds_hi"]].round(4).to_string(index=False),flush=True)
        print(summary.round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--seeds",type=int,nargs="+",default=[42,7,109])
    a.add_argument("--score-only",action="store_true")
    opts=a.parse_args()
    if not opts.score_only:
        setup()
        cache=held_archive()
        for s in opts.seeds:
            for j in range(4):
                fold(s,j,cache)
    score(tuple(opts.seeds))
