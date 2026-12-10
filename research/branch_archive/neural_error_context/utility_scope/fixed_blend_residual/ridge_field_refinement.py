"""Fit an auditable low-complexity residual on the same causal input packet."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from fit_dynamic import setup
from fit_phase import GZIP,output_rows,save,trusted
from score_blend import KEYS,read
from score_mixed_piv import group_intervals,scope_folds
from score_split_state import BASE as COMPARISON_BASE,book,comparisons

from calibration_data import SERIES,held_archive,held_fold,source_fold
from fit_field_refinement import BASE,OUT as NEURAL
from stage_refinement_fields import HERE,OUT as SOURCE,SEEDS,filestamp

OUT=HERE/"matched_ridge"
METHOD="matched_ridge"
ALPHAS=(.0001,.003,.03,.3)


def gather(p):
    t=p.query.shape[2]
    past=p.support.unsqueeze(2).expand(-1,-1,t,-1,-1)
    own=torch.cat((past,p.query),1)
    neighborhood=F.avg_pool3d(own,(1,3,3),stride=1,padding=(0,1,1),count_include_pad=False)
    previous=torch.cat((p.query[:,:,:1],p.query[:,:,:-1]),2)
    feature=torch.cat((own,neighborhood,p.query-previous),1)
    n,c,t,h,w=feature.shape
    x=feature.permute(0,2,3,4,1).reshape(n,t*h*w,c).to(torch.float64)
    return torch.cat((x,x.new_ones((n,x.shape[1],1))),dim=2)


def moments(p,y,meta):
    x=gather(p)
    n,_,t,H,W=p.mean.shape
    delta=(y-p.mean)/p.scale
    yt=F.pixel_unshuffle(delta.permute(0,2,1,3,4).reshape(n*t,2,H,W),4)
    z=yt.reshape(n,t,32,H//4,W//4).permute(0,1,3,4,2).reshape(n,-1,32).to(torch.float64)
    batch=x.shape[1]
    result={}
    # Each row in a block has exact physical-scale weight; combine blocks by original.
    val=p.scale.flatten().double().square()
    for file,r in meta.groupby("file"):
        i=torch.as_tensor(r.index.to_numpy(),device=x.device)
        scale=val[i].view(-1,1,1).sqrt()
        a=(x[i]*scale).flatten(0,1)
        b=(z[i]*scale).flatten(0,1)
        count=len(i)*batch
        result[file]=dict(group=int(r.group.iloc[0]),gram=(a.T@a)/count,
                          rhs=(a.T@b)/count,offset=b.square().sum()/count)
    return result


def mean(bank):
    return tuple(torch.stack([v[k] for v in bank]).mean(0) for k in ("gram","rhs","offset"))


def model(block,penalty):
    gram,rhs,_=block
    reg=torch.eye(gram.shape[0],device=gram.device,dtype=gram.dtype)*penalty
    reg[-1,-1]=0
    return torch.linalg.solve(gram+reg,rhs)


def value(block,w):
    gram,rhs,base=block
    return float((base+(w*(gram@w)).sum()-2*(w*rhs).sum())/w.shape[1])


def choose(moment):
    tested=[]
    for g in sorted({v["group"] for v in moment.values()}):
        a=mean([v for v in moment.values() if v["group"]!=g])
        b=mean([v for v in moment.values() if v["group"]==g])
        for alpha in ALPHAS:
            cost=value(b,model(a,alpha))
            assert np.isfinite(cost) and cost>0
            tested.append(dict(inner_group=g,penalty=alpha,mse=cost))
    t=pd.DataFrame(tested)
    selected=float(t.groupby("penalty").mse.mean().idxmin())
    return model(mean(list(moment.values())),selected),selected,t


def forecast(p,w):
    x=gather(p)
    n,_,t,H,W=p.mean.shape
    z=(x@w).float().reshape(n,t,H//4,W//4,32).permute(0,1,4,2,3).reshape(n*t,32,H//4,W//4)
    out=F.pixel_shuffle(z,4).reshape(n,t,2,H,W).transpose(1,2)*p.scale
    return p.mean+out


def run(fold,seed,cache):
    source,p,y,ids=source_fold(fold,seed)
    w,selected,trace=choose(moments(p,y,source))
    out=OUT/str(seed)/str(fold)
    out.mkdir(exist_ok=True,parents=True)
    trace.to_csv(out/"source_selection.csv",index=False)
    torch.save(dict(coefficient=w.cpu()),out/"fit.pt")
    scope,rows,packet,truth,refs=held_fold(fold,seed,cache)
    records=[]
    target,center=truth.cpu(),packet.mean.cpu()
    field=forecast(packet,w).cpu()
    known=read(NEURAL/str(seed)/str(fold)/scope,"physical_leads.csv.gz")
    # Match the existing fixed-half lead references while adding just the ridge field.
    output_rows(records,rows,METHOD,144,seed,field,target,center)
    out_scope=out/scope
    out_scope.mkdir(exist_ok=True)
    tb=pd.DataFrame(records)
    assert set(known.input_sha256)==set(tb.input_sha256)
    tb.to_csv(out_scope/"physical_leads.csv.gz",index=False,compression=GZIP)
    save(out_scope,scope=scope,seed=seed,windows=len(rows),new_native_denoises=0,new_confirmation_opened=0)
    save(out,seed=seed,fold=fold,source_model=filestamp(NEURAL/str(seed)/str(fold)/"definition.json"),
         source_audit=filestamp(SOURCE/"target_disjoint.json"),selected=selected,parameters=int(w.numel()),
         code=filestamp(Path(__file__)),source_windows=len(source),new_native_denoises=0,new_confirmation_opened=0)
    print(seed,fold,selected,"completed",flush=True)


def scoring(scope,seeds):
    all_=[]
    for seed in seeds:
        for fold in scope_folds(scope):
            all_.append(read(OUT/str(seed)/str(fold)/scope,"physical_leads.csv.gz"))
            x=read(NEURAL/str(seed)/str(fold)/scope,"physical_leads.csv.gz")
            all_.append(x[x.checkpoint.eq(144)])
    raw=pd.concat(all_,ignore_index=True)
    p=book(raw,seeds)
    table=comparisons(p,pd.DataFrame(columns=KEYS),checks={METHOD:("fixed_half","direct","outside","motion_specialist","ordinary_ridge")})
    table=group_intervals(table,p,pd.DataFrame(columns=KEYS),raw)
    key="pilot" if len(seeds)==1 else "repeat"
    path=OUT/"scores"/key/scope
    path.mkdir(exist_ok=True,parents=True)
    table.to_csv(path/"paired.csv",index=False)
    p.to_csv(path/"files.csv.gz",index=False,compression=GZIP)
    save(path,scope=scope,seeds=list(seeds),new_native_denoises=0,new_confirmation_opened=0)
    print(scope,flush=True)
    print(table.query('rate=="pooled" and seed=="mean_seed" and metric=="mse"')[
        ["reference","effect_pct","reynolds_lo","reynolds_hi"]].round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--seeds",type=int,nargs="+",default=[42])
    a.add_argument("--mode",choices=("fit","score"),required=True)
    p=a.parse_args()
    if p.mode=="fit":
        setup()
        cache=held_archive()
        for seed in p.seeds:
            for j in range(4):
                run(j,seed,cache)
    else:
        for name in SERIES:
            scoring(name,tuple(p.seeds))
