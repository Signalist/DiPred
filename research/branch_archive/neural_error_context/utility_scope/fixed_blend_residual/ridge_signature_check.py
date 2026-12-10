"""Match sign removal and decompose learned vector utility outside the field span."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fit_dynamic import setup
from fit_phase import GZIP,output_rows,save,trusted
from fit_field_refinement import OUT as NEURAL
from score_blend import KEYS,read
from score_mixed_piv import group_intervals,scope_folds
from score_split_state import book,comparisons

from calibration_data import SERIES,held_archive,held_fold,source_fold
from ridge_field_refinement import METHOD,OUT as RIDGE,forecast,mean,model,moments
from refinement_net import project
from stage_refinement_fields import HERE,filestamp

OUT=HERE/"ridge_signature"
UNSIGNED="matched_ridge_unsigned"


def no_sign(p):
    return replace(p,support=torch.cat((p.support[:,:8],p.support[:,8:].abs()),dim=1))


def evaluate(fold,seed,cache):
    scope,rows,p,y,_=held_fold(fold,seed,cache)
    raw_path=RIDGE/str(seed)/str(fold)
    spec=trusted(raw_path,"fit.pt")
    alpha=spec["selected"]
    w=torch.load(raw_path/"fit.pt",map_location="cpu",weights_only=True)["coefficient"].to(p.mean.device)
    direct=forecast(p,w)
    source,q,training,_=source_fold(fold,seed)
    unsigned_moments=moments(no_sign(q),training,source)
    unsigned_w=model(mean(list(unsigned_moments.values())),alpha)
    guess=forecast(no_sign(p),unsigned_w)
    target=y.cuda()
    baseline=p.mean
    direction=p.difference
    predictions=((METHOD,direct),(UNSIGNED,guess))
    records,terms=[],[]
    for name,out in predictions:
        d=out-baseline
        projected=project(d,direction)
        perpendicular=d-projected
        residual=target-baseline
        dims=(1,2,3,4)
        energy=lambda x:x.square().mean(dims)
        benefit=lambda e,x:2*(e*x).mean(dims)-energy(x)
        span=benefit(residual,projected)
        outside=benefit(residual,perpendicular)
        full=benefit(residual,d)
        full_net=energy(residual)-energy(target-out)
        torch.testing.assert_close(span+outside,full,rtol=2e-5,atol=2e-9)
        torch.testing.assert_close(full,full_net,rtol=2e-5,atol=2e-9)
        ed=residual-residual.mean(2,keepdim=True)
        dd=d-d.mean(2,keepdim=True)
        k=["group","file","input_sha256","origin","rate","panel"]
        terms.append(rows[k].assign(seed=seed,arm=name,scope=scope,**{
            name0:value.cpu().numpy() for name0,value in dict(
                span_net=span,outside_net=outside,dynamic_net=benefit(ed,dd),total_net=full,
                half_mse=energy(residual),span_energy=energy(projected),outside_energy=energy(perpendicular),
            ).items()}))
        output_rows(records,rows,name,144,seed,out.cpu(),target.cpu(),baseline.cpu())
    place=OUT/str(seed)/str(fold)
    place.mkdir(exist_ok=True,parents=True)
    torch.save(dict(coefficient=unsigned_w.cpu()),place/"fit_unsigned.pt")
    a=pd.DataFrame(records)
    t=read(raw_path/scope,"physical_leads.csv.gz")
    proof=a[a.arm.eq(METHOD)].merge(t,on=["file","input_sha256","lead"],validate="one_to_one",suffixes=("","_old"))
    assert len(proof)==len(t)
    np.testing.assert_allclose(proof.mse,proof.mse_old,rtol=6e-6,atol=2e-9)
    a.to_csv(place/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(terms,ignore_index=True).to_csv(place/"utility.csv.gz",index=False,compression=GZIP)
    save(place,arm=UNSIGNED,signed_fit=filestamp(raw_path/"receipt.json"),scope=scope,seed=seed,fold=fold,
         shared_inner_penalty=alpha,code=filestamp(Path(__file__)),new_native_denoises=0,new_confirmation_opened=0)
    print(seed,fold,"signed/unsigned decomposition",flush=True)


def score(seeds):
    for scope in SERIES:
        combined,data=[],[]
        for seed in seeds:
            for fold in scope_folds(scope):
                here=OUT/str(seed)/str(fold)
                combined.append(read(here,"physical_leads.csv.gz"))
                baseline=read(NEURAL/str(seed)/str(fold)/scope,"physical_leads.csv.gz")
                combined.append(baseline[baseline.arm.eq("frozen_split")&baseline.checkpoint.eq(144)])
                data.append(read(here,"utility.csv.gz"))
        raw=pd.concat(combined,ignore_index=True)
        f=book(raw,seeds)
        x=pd.concat(data,ignore_index=True)
        values=["span_net","outside_net","dynamic_net","half_mse","total_net","span_energy","outside_energy"]
        files=x.groupby(["file","group","seed","arm"])[values].mean().groupby(level=[0,1,3]).mean().reset_index()
        result=files.groupby("arm")[values].mean().reset_index()
        for metric in ("span","outside","dynamic","total"):
            result[metric+"_pct_of_baseline"]=100*result[metric+"_net"]/result.half_mse
        empty=pd.DataFrame(columns=KEYS)
        uncertainty=group_intervals(comparisons(f,empty,checks={METHOD:(UNSIGNED,)}),f,empty,raw)
        out=OUT/"scores"/scope
        out.mkdir(exist_ok=True,parents=True)
        files.to_csv(out/"files.csv",index=False)
        result.to_csv(out/"utility.csv",index=False)
        uncertainty.to_csv(out/"signed_comparison.csv",index=False)
        save(out,scope=scope,seeds=list(seeds),shared_penalty=True,code=filestamp(Path(__file__)),
             new_native_denoises=0,new_confirmation_opened=0)
        print(scope,flush=True)
        print(result[["arm","span_pct_of_baseline","outside_pct_of_baseline","dynamic_pct_of_baseline",
                      "total_pct_of_baseline"]].round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--seeds",type=int,nargs="+",default=[42,7,109])
    a.add_argument("--score-only",action="store_true")
    opts=a.parse_args()
    if not opts.score_only:
        setup()
        cache=held_archive()
        for seed in opts.seeds:
            for fold in range(4):
                evaluate(fold,seed,cache)
    score(tuple(opts.seeds))
