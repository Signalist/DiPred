"""Decompose the actual held first residual into a physical span and its complement."""

from pathlib import Path

import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file,write
from fit_initial_seed import OUT as FIT,restore,prediction
from fit_measured_scope import SEEDS,with_columns
from fit_signed_state import inputs,readouts
from initial_inputs import ROOT,KEYS,fields,fold,observed,sources
from initial_seed import features
from issue_nested_motion import OUT as ANCHOR
from physical_scores import fit_scores
from probe_first_frame import attainable,fit_axes,legal_fields,utility
from run_innovations import read_json
from score_external import GZIP

OUT=ROOT/"seed_attribution"
MODES=("seed_signed","seed_motion","seed_mispaired")


@torch.no_grad()
def run():
    p,g,m,evidence=sources()
    bank=fields((*p.values(),m))
    note=read_json(ANCHOR/"receipt.json")
    path=CACHE/note["cache"]
    assert sha_file(path)==note["cache_sha256"]
    ref=torch.load(path,map_location="cpu",weights_only=True)
    reports,terms=[],[]
    for f,h in enumerate(g):
        _,_,train,panel,held,ids,scope=fold(p,h,m,f)
        fixed=ref["folds"][f]
        assert fixed["outer_rows"]==held["rows"][KEYS].to_dict("records")
        d,v=(fixed[k].cuda() for k in ("train","outer"))
        x=observed(train,bank)
        legal=observed(held,bank)
        _,a,r=legal_fields(train,x,d,48200+f)
        _,axes,clock=legal_fields(held,legal,v,27890+f)
        ref_axes=tuple(z.squeeze(2) for z in a)
        checked_axes=tuple(z.squeeze(2) for z in axes)
        weights=fit_axes(train["y"][:,:,0]-d[:,:,0],ref_axes,r)
        simple=(weights[clock-1,:,None,None,None]*torch.stack(checked_axes,dim=1)).sum(dim=1)
        norm=simple.square().mean((1,2,3),keepdim=True).sqrt()
        design=features(held,legal,v,27890+f)
        truth=inputs(panel,ids)
        for seed in SEEDS:
            archive=FIT/str(seed)
            verified=read_json(archive/"receipt.json")
            fields_now={"fixed_motion":torch.zeros_like(simple),"source_axes":simple}
            for name in MODES:
                branch=archive/f"{f}/{name}"
                assert sha_file(branch/"receipt.json")==verified["fits"][f"{f}/{name}"]
                change=prediction(restore(branch,480),design,name).cuda()
                fields_now[name]=change
                energy=change.square().mean((1,2,3),keepdim=True).sqrt()
                fields_now[name+"_equal_source_energy"]=change*(norm/energy.clamp_min(1e-9))
            d1=fields_now["seed_signed"]
            inside=attainable(d1,checked_axes)
            outside=d1-inside
            err=(inside*outside).flatten(1).mean(dim=1).abs().max().item()
            assert err<1e-9
            fields_now.update(learned_span=inside,learned_complement=outside)
            residual=held["y"][:,:,0]-v[:,:,0]
            for key,delta in fields_now.items():
                fore=v.clone()
                fore[:,:,0]+=delta
                reports.extend(dict(r,scope=scope) for r in readouts(truth,fore,key,0 if key=="fixed_motion" else 480,
                                                                    seed,"measured",f))
                terms.extend(dict(r,seed=seed) for r in utility(residual,delta,truth.rows,key,f,scope,"outer"))
        print(f,scope,"directions and physical energy checked",flush=True)
    OUT.mkdir(exist_ok=True)
    q=with_columns(pd.DataFrame(reports))
    index=["scope","file","boundary","seed","rate","arm","checkpoint"]
    assert not q.duplicated(index+["lead"]).any() and q.groupby(index).lead.nunique().eq(20).all()
    comparisons=[(a,b) for a in ("seed_signed","learned_span","learned_complement") for b in ("fixed_motion","source_axes")]
    comparisons.extend(("seed_signed",b) for b in (*MODES[1:],"learned_span","learned_complement"))
    comparisons.extend(("seed_signed_equal_source_energy",b) for b in ("source_axes",*(a+"_equal_source_energy" for a in MODES[1:])))
    score=fit_scores(q,comparisons,(480,))
    align=pd.DataFrame(terms)
    items=["base_mse","twice_alignment","increment_energy","improvement"]
    summary=align.groupby(["scope","arm","file"])[items].mean().groupby(level=["scope","arm"]).mean().reset_index()
    for m in items[1:]:
        summary[m+"_percent_of_fixed"]=100*summary[m]/summary.base_mse
    results={"physical_leads.csv.gz":q,"paired.csv":score,"utility.csv":align,"alignment.csv":summary}
    for f,d in results.items():
        d.to_csv(OUT/f,index=False,compression=GZIP if f.endswith(".gz") else None)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),protocol=sha_file(ROOT/"SEED_ATTRIBUTION_PROTOCOL.md"),
          nested=sha_file(ANCHOR/"receipt.json"),models={str(s):sha_file(FIT/str(s)/"receipt.json") for s in SEEDS},
          data=evidence,new_native_denoises=0,new_confirmation_opened=0,products={f:sha_file(OUT/f) for f in results}))
    print(score.query("view=='full'&rate==0&metric=='first'")[
        ["scope","arm","reference","effect_pct","file_lo","file_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    run()
