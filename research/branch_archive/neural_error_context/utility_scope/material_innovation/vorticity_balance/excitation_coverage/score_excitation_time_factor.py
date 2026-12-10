"""Score forcing and time coverage effects on four fixed evaluation panels."""
import argparse

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from excitation_data import POOLS,ROOT
from fit_excitation_time_factor import FAMILIES,OUT as FIT,STEPS
from regime_data import CENTER,HISTORY
from score_components import checked,views
from score_coverage import compare
from score_grouped import grouped_bounds
from score_signed_state import exact,signed

OUT=ROOT/"time_score"
ALTERNATIVES=("middle","mixed")
BASE=(CENTER,HISTORY,"native","simple_refit","strong_direct","ordinary_ridge","empirical")
NAMES={CENTER:"Released strongest forecast",HISTORY:"Strict history","native":"Native DiPred",
       "middle_broad_field_blank":"Broad excitation, middle only","mixed_broad_field_blank":"Broad excitation, mixed time",
       "middle_narrow_field_blank":"Narrow excitation, middle only","mixed_narrow_field_blank":"Narrow excitation, mixed time",
       "mixed_broad_field_signed":"Broad excitation, mixed time and signed support"}


def contrasts():
    pairs=[]
    for f in FAMILIES:
        for g in POOLS:
            pairs.append((f"mixed_{g}_field_{f}",f"middle_{g}_field_{f}"))
        for t in ALTERNATIVES:
            pairs.append((f"{t}_broad_field_{f}",f"{t}_narrow_field_{f}"))
            for g in POOLS:
                pairs.extend((f"{t}_{g}_field_{f}",b) for b in BASE)
    pairs.extend((f"{t}_{g}_field_signed",f"{t}_{g}_field_blank") for t in ALTERNATIVES for g in POOLS)
    return pairs


def score(data,key):
    rows=[]
    pairs=contrasts()
    for scope,p in data.groupby("scope"):
        for view,s,metrics in views(p):
            for step in STEPS:
                r=s[s.checkpoint.isin((0,step))]
                g=r.assign(clock=r.rate,label=r.arm).groupby(["domain","group","file","clock","label"],as_index=False)[list(metrics)].mean()
                have=set(g.label)
                for a,b in pairs:
                    if not {a,b}<=have:
                        continue
                    for m in metrics:
                        ci,n=grouped_bounds(g,m,a,b)
                        for k in compare(g,m,a,b):
                            if k["domain"]!="macro":
                                i=k["rate"]
                                rows.append(dict(seed_set=key,scope=scope,view=view,checkpoint=step,arm=a,reference=b,
                                    metric=m,groups=n,group_lo=ci[0,i],group_hi=ci[1,i],**k))
    return rows


def main(seeds):
    records,terms,rows=[],[],[]
    checks,proofs={},{}
    for seed in seeds:
        fold=FIT/str(seed)
        p=checked(fold,"physical_leads.csv.gz")
        u=checked(fold,"signed_leads.csv.gz")
        checks[str(seed)]=exact(p,u)
        proofs[str(seed)]=sha_file(fold/"receipt.json")
        records.append(p)
        terms.append(u)
        rows.extend(score(p,str(seed)))
    data=pd.concat(records,ignore_index=True)
    if len(seeds)>1:
        rows.extend(score(data,"all"))
    dest=OUT/("_".join(map(str,seeds)))
    dest.mkdir(parents=True,exist_ok=True)
    table=pd.DataFrame(rows)
    table.to_csv(dest/"paired.csv",index=False)
    pd.concat([signed(p).assign(scope=s) for s,p in pd.concat(terms,ignore_index=True).groupby("scope")],ignore_index=True
              ).to_csv(dest/"signed_summary.csv",index=False)
    all_curves=[]
    for (scope,rate),p in data[data.arm.isin(NAMES)&data.checkpoint.isin((0,STEPS[-1]))].groupby(["scope","rate"]):
        c=p.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert c.index.tolist()==list(range(1,21))
        render(c,{k:v for k,v in NAMES.items() if k in c},dest/f"{scope}_{rate}")
        all_curves.append(c.reset_index().assign(scope=scope,rate=rate))
    pd.concat(all_curves,ignore_index=True).to_csv(dest/"curves.csv",index=False)
    imgs=list(dest.glob("*.png"))
    assert len(imgs)==16 and all(Image.open(f).size==(1500,600) for f in imgs)
    write(dest/"receipt.json",dict(code=sha_file(__file__),fits=proofs,decomposition=checks,
        new_native_denoises=0,new_confirmation_opened=0,products={f.name:sha_file(f) for f in dest.iterdir() if f.name!="receipt.json"}))
    q=table.query("rate==0 & view=='full' & metric=='mse'")
    q=q[(q.arm.str.startswith("mixed_broad")|q.arm.str.startswith("middle_broad"))&q.reference.isin(
        ("full_ensemble","middle_broad_field_blank","middle_broad_field_signed","mixed_broad_field_blank"))]
    cols=["seed_set","scope","checkpoint","arm","reference","effect_pct","file_lo","file_hi"]
    print(q.loc[:,cols].round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--seeds",nargs="+",type=int,default=[42])
    main(a.parse_args().seeds)
