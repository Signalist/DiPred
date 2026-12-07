"""Evaluate the learned surrogate and its cross-fitted downstream correction separately."""
import argparse

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from fit_regime_probe import OUT as OLD,STEPS
from fit_surrogate_regime import ARMS, OUT as FIT
from regime_data import CENTER,HISTORY,ROOT
from score_components import checked,views
from score_coverage import compare
from score_grouped import grouped_bounds
from score_regime_probe import orient
from score_signed_state import exact,signed
from short_surrogate import OUT as SHORT,STEPS as SHORT_STEPS

OUT=ROOT/"surrogate_score"
NAMES={CENTER:"Released DiPred forecast",HISTORY:"Strict history","native":"Native DiPred",
       "learned_signed":"Learned signed support","learned_power":"Learned support amplitude",
       "matched_old_sign":"Equal-energy old residual","prior_signed":"Original signed support"}
REF=(CENTER,HISTORY,"native","simple_refit","strong_direct","ordinary_ridge","empirical",
     "released_blend","prior_signed","source_tile_mean")
PAIRS=(("learned_signed","learned_power"),("learned_signed","matched_old_sign"),
       *((a,b) for a in ARMS for b in REF))


def pairs(raw,key):
    result=[]
    for view,frame,metrics in views(raw):
        for step in STEPS:
            x=frame[frame.checkpoint.isin((0,step))]
            g=x.assign(clock=x.rate,label=x.arm).groupby(["domain","group","file","clock","label"],as_index=False)[list(metrics)].mean()
            have=set(g.label)
            for a,b in PAIRS:
                if a not in have or b not in have:
                    continue
                for m in metrics:
                    ci,n=grouped_bounds(g,m,a,b)
                    for r in compare(g,m,a,b):
                        if r["domain"]!="macro":
                            k=r["rate"]
                            result.append(dict(seed_set=key,view=view,checkpoint=step,arm=a,reference=b,metric=m,groups=n,
                                group_lo=ci[0,k],group_hi=ci[1,k],**r))
    return result


def forecast_pairs(raw,key):
    out=[]
    for scope,p in raw.groupby("scope"):
        sets=[("all",0,p)]
        sets.extend(("lead",i,x) for i,x in p.groupby("lead"))
        sets.extend(("cut",i,x) for i,x in p.groupby("cut"))
        for kind,level,data in sets:
            for step in SHORT_STEPS:
                q=data[data.checkpoint.isin((0,step))]
                g=q.assign(domain="numerical",clock=q.rate,label=q.arm).groupby(
                    ["domain","group","file","clock","label"],as_index=False).mse.mean()
                ci,n=grouped_bounds(g,"mse","learned_short","frozen_short")
                for row in compare(g,"mse","learned_short","frozen_short"):
                    if row["domain"]!="macro":
                        k=row["rate"]
                        out.append(dict(seed_set=key,scope=scope,view=kind,level=level,checkpoint=step,
                            groups=n,group_lo=ci[0,k],group_hi=ci[1,k],**row))
    return out


def main(seeds):
    frame_list,diag,tile,short_raw,pairwise,auxiliary=[],[],[],[],[],[]
    proofs,checks={},{}
    for seed in seeds:
        folder=FIT/str(seed)
        data=checked(folder,"physical_leads.csv.gz")
        energy=checked(folder,"signed_leads.csv.gz")
        tiles=checked(folder,"signed_tiles.csv.gz")
        old=checked(OLD/str(seed),"physical_leads.csv.gz")
        aux=checked(SHORT/str(seed),"short_leads.csv.gz")
        old=old[old.arm.isin(("signed","source_tile_mean"))].copy()
        old.loc[old.arm.eq("signed"),"arm"]="prior_signed"
        all_models=pd.concat((data,old),ignore_index=True)
        checks[str(seed)]=exact(data,energy)
        proofs[str(seed)]={k:sha_file(base/str(seed)/"receipt.json") for k,base in
                          (("learned_short",SHORT),("learner",FIT),("prior",OLD))}
        frame_list.append(all_models)
        diag.append(energy)
        tile.append(tiles)
        short_raw.append(aux)
        pairwise.extend(pairs(all_models,str(seed)))
        auxiliary.extend(forecast_pairs(aux,str(seed)))
    merged=pd.concat(frame_list,ignore_index=True)
    if len(seeds)>1:
        pairwise.extend(pairs(merged,"all"))
        auxiliary.extend(forecast_pairs(pd.concat(short_raw,ignore_index=True),"all"))
    dest=OUT/("_".join(map(str,seeds)))
    dest.mkdir(parents=True,exist_ok=True)
    p=pd.DataFrame(pairwise)
    q=pd.DataFrame(auxiliary)
    p.to_csv(dest/"paired.csv",index=False)
    q.to_csv(dest/"short_paired.csv",index=False)
    signed(pd.concat(diag,ignore_index=True)).to_csv(dest/"signed_summary.csv",index=False)
    file,agg=orient(pd.concat(tile,ignore_index=True))
    file.to_csv(dest/"direction_by_file.csv",index=False)
    agg.to_csv(dest/"direction.csv",index=False)
    curves=[]
    for rate,frame in merged[merged.arm.isin(NAMES)&merged.checkpoint.isin((0,STEPS[-1]))].groupby("rate"):
        v=frame.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert v.index.tolist()==list(range(1,21))
        render(v,NAMES,dest/f"surrogate_rate{rate}")
        curves.append(v.reset_index().assign(rate=rate))
    pd.concat(curves,ignore_index=True).to_csv(dest/"curves.csv",index=False)
    imgs=list(dest.glob("*.png"))
    assert len(imgs)==4 and all(Image.open(f).size==(1500,600) for f in imgs)
    write(dest/"receipt.json",dict(code=sha_file(__file__),fit=proofs,decomposition=checks,
        new_native_denoises=0,new_confirmation_opened=0,
        products={f.name:sha_file(f) for f in dest.iterdir() if f.name!="receipt.json"}))
    cols=["seed_set","checkpoint","rate","arm","reference","effect_pct","file_lo","file_hi","candidate_mse","reference_mse"]
    print(p.query("view=='full' & metric=='mse' & reference in ['full_ensemble','learned_power','matched_old_sign','prior_signed']")
          .loc[:,cols].round(6).to_string(index=False),flush=True)
    print(q.query("view=='all' & scope=='outer_held'").loc[:,[k for k in cols if k not in ("arm","reference")]]
          .round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",nargs="+",type=int,default=[42])
    main(parser.parse_args().seeds)
