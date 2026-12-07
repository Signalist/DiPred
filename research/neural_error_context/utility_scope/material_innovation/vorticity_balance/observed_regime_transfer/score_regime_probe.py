"""Score signed direction prediction and actual corrected fields on original files."""
import argparse

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from fit_regime_probe import OUT as PROBE, STEPS
from regime_data import ARMS, CENTER, HISTORY, ROOT
from score_components import checked, views
from score_coverage import compare
from score_external import METRICS
from score_grouped import grouped_bounds
from score_signed_state import exact,signed

OUT=ROOT/"probe_score"
EXTRA=("source_tile_mean","oracle_two_axes","oracle_orthogonal_native")
REFS=(CENTER,HISTORY,"native","simple_refit","strong_direct","ordinary_ridge","empirical","released_blend")
PAIRS=(("signed","clock_motion"),("signed","power"),("signed","mismatch"),
       *((a,r) for a in (*ARMS,*EXTRA) for r in REFS),
       *((a,"source_tile_mean") for a in ARMS))
LABELS={CENTER:"Released DiPred course",HISTORY:"Strict history", "native":"Native DiPred",
        "signed":"Signed local support","clock_motion":"Clock and observed motion",
        "mismatch":"Mismatched support","source_tile_mean":"Source empirical tile mean"}


def related_scores(data,key,comparisons=PAIRS):
    result=[]
    for view,values,metrics in views(data):
        for step in STEPS:
            chosen=values[values.checkpoint.isin((0,step))]
            q=chosen.assign(clock=chosen.rate,label=chosen.arm).groupby(
                ["domain","group","file","clock","label"],as_index=False)[list(metrics)].mean()
            have=set(q.label)
            for a,b in comparisons:
                if a not in have or b not in have:
                    continue
                for metric in metrics:
                    interval,n=grouped_bounds(q,metric,a,b)
                    for r in compare(q,metric,a,b):
                        if r["domain"]!="macro":
                            rate=r["rate"]
                            result.append(dict(seed_set=key,view=view,checkpoint=step,arm=a,reference=b,metric=metric,
                                groups=n,group_lo=interval[0,rate],group_hi=interval[1,rate],**r))
    return result


def orient(tile):
    valid=tile[tile.valid].copy()
    valid["error"]=(valid.prediction-valid.actual).pow(2)
    valid["alignment"]=2*valid.prediction*valid.actual
    valid["energy"]=valid.prediction.pow(2)
    valid["ref"]=valid.actual.pow(2)
    valid["sgn"]=np.sign(valid.prediction).eq(np.sign(valid.actual)).astype(float)
    valid["weighted_sign"]=valid.sgn*valid.actual.abs()
    valid["weight"]=valid.actual.abs()
    keys=["seed","checkpoint","arm","file","group","rate","direction","time_block"]
    vals=["error","alignment","energy","ref","sgn","weighted_sign","weight"]
    by=valid.groupby(keys,as_index=False)[vals].mean()
    keys=[k for k in keys if k not in ("file","group")]
    combined=by.groupby(keys,as_index=False)[vals].mean()
    combined["sign_accuracy_weighted"]=combined.weighted_sign/combined.weight.mask(combined.weight.eq(0))
    combined["projected_gain_pct"]=100*(combined.ref-combined.error)/combined.ref
    return by,combined


def main(seeds):
    check,curves,pack,result,refs,direction={},[],[],[],{},[]
    terms=[]
    for seed in seeds:
        folder=PROBE/str(seed)
        r=checked(folder,"physical_leads.csv.gz")
        s=checked(folder,"signed_leads.csv.gz")
        z=checked(folder,"signed_tiles.csv.gz")
        result.extend(related_scores(r,str(seed)))
        check[str(seed)]=exact(r,s)
        refs[str(seed)]=sha_file(folder/"receipt.json")
        pack.append(r)
        terms.append(s)
        direction.append(z)
    dest=OUT/("_".join(map(str,seeds)))
    dest.mkdir(parents=True,exist_ok=True)
    raw=pd.concat(pack,ignore_index=True)
    if len(seeds)>1:
        result.extend(related_scores(raw,"all"))
    table=pd.DataFrame(result)
    table.to_csv(dest/"paired.csv",index=False)
    signed(pd.concat(terms,ignore_index=True)).to_csv(dest/"signed_summary.csv",index=False)
    file,summary=orient(pd.concat(direction,ignore_index=True))
    file.to_csv(dest/"tile_orientation_by_file.csv",index=False)
    summary.to_csv(dest/"tile_orientation.csv",index=False)
    for rate,p in raw[raw.arm.isin(LABELS)&raw.checkpoint.isin((0,STEPS[-1]))].groupby("rate"):
        v=p.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert v.index.tolist()==list(range(1,21))
        curves.append(v.reset_index().assign(rate=rate))
        render(v,{k:label for k,label in LABELS.items() if k in v},dest/f"regime_rate{rate}")
    pd.concat(curves,ignore_index=True).to_csv(dest/"curves.csv",index=False)
    charts=list(dest.glob("*.png"))
    assert len(charts)==4 and all(Image.open(p).size==(1500,600) for p in charts)
    write(dest/"receipt.json",dict(code=sha_file(__file__),fitted=refs,decomposition=check,
        new_native_denoises=0,new_confirmation_opened=0,products={p.name:sha_file(p) for p in dest.iterdir() if p.name!="receipt.json"}))
    k=["seed_set","checkpoint","rate","arm","reference","metric","effect_pct","file_lo","file_hi","candidate_mse","reference_mse"]
    print(table.query("view=='full' & metric=='mse' & reference in ['clock_motion','power','mismatch','full_ensemble']").loc[:,k]
          .round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",nargs="+",type=int,default=[42])
    main(p.parse_args().seeds)
