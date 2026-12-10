"""Compare the matched replacements and actual forecast risks by original trajectory."""
import argparse

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from excitation_data import POOLS,ROOT
from fit_excitation_coverage import ARMS,OUT as FIT,STEPS
from regime_data import CENTER,HISTORY
from score_components import checked,views
from score_coverage import compare
from score_grouped import grouped_bounds
from score_regime_probe import orient
from score_signed_state import exact,signed

OUT=ROOT/"score"
BASE=(CENTER,HISTORY,"native","simple_refit","strong_direct","ordinary_ridge","empirical","released_blend")
NAMES={CENTER:"Released strong forecast", HISTORY:"Strict history", "native":"Native DiPred",
       "narrow_projection_signed":"Narrow signed direction", "broad_projection_signed":"Broad signed direction",
       "narrow_field_signed":"Narrow signed field", "broad_field_signed":"Broad signed field"}
PAIRS=tuple((f"broad_{a}",f"narrow_{a}") for a in ARMS)+tuple(
    (f"{q}_{a}",b) for q in POOLS for a in ARMS for b in BASE)+tuple(
    (f"{q}_{a}",f"{q}_{b}") for q in POOLS for a,b in (("projection_signed","projection_power"),("field_signed","field_blank")))


def paired(data,tag):
    records=[]
    for scope,subset in data.groupby("scope"):
        for view,frame,metrics in views(subset):
            for step in STEPS:
                x=frame[frame.checkpoint.isin((0,step))]
                g=x.assign(clock=x.rate,label=x.arm).groupby(["domain","group","file","clock","label"],as_index=False)[list(metrics)].mean()
                have=set(g.label)
                for a,b in PAIRS:
                    if not {a,b}<=have:
                        continue
                    for m in metrics:
                        ci,n=grouped_bounds(g,m,a,b)
                        for row in compare(g,m,a,b):
                            if row["domain"]!="macro":
                                k=row["rate"]
                                records.append(dict(scope=scope,view=view,seed_set=tag,checkpoint=step,arm=a,reference=b,metric=m,
                                    groups=n,group_lo=ci[0,k],group_hi=ci[1,k],**row))
    return records


def contrasts(table):
    records=[]
    for (scope,seed,step,view,metric,rate),q in table.groupby(["scope","seed_set","checkpoint","view","metric","rate"]):
        for family,base in (("projection","power"),("field","blank")):
            t=q[(q.arm==f"broad_{family}_signed")&(q.reference==f"narrow_{family}_signed")]
            r=q[(q.arm==f"broad_{family}_{base}")&(q.reference==f"narrow_{family}_{base}")]
            if len(t)==len(r)==1:
                a,b=t.iloc[0],r.iloc[0]
                d=(a.reference_mse-a.candidate_mse)-(b.reference_mse-b.candidate_mse)
                records.append(dict(scope=scope,seed_set=seed,checkpoint=step,view=view,metric=metric,rate=rate,
                    family=family,signed_coverage_effect_pct=a.effect_pct,control_coverage_effect_pct=b.effect_pct,
                    differential_mse_improvement=d))
    return pd.DataFrame(records)


def main(seeds):
    raw,diag,physical,axis=[],[],[],[]
    checks,proof={},{}
    for seed in seeds:
        fim=FIT/str(seed)
        p=checked(fim,"physical_leads.csv.gz")
        e=checked(fim,"signed_leads.csv.gz")
        if (fim/"signed_tiles.csv.gz").exists():
            axis.append(checked(fim,"signed_tiles.csv.gz"))
        checks[str(seed)]=exact(p,e)
        proof[str(seed)]=sha_file(fim/"receipt.json")
        raw.append(p)
        diag.append(e)
        physical.extend(paired(p,str(seed)))
    data=pd.concat(raw,ignore_index=True)
    if len(seeds)>1:
        physical.extend(paired(data,"all"))
    dest=OUT/("_".join(map(str,seeds)))
    dest.mkdir(parents=True,exist_ok=True)
    table=pd.DataFrame(physical)
    table.to_csv(dest/"paired.csv",index=False)
    contrasts(table).to_csv(dest/"factorial.csv",index=False)
    energy=pd.concat(diag,ignore_index=True)
    pd.concat([signed(p).assign(scope=s) for s,p in energy.groupby("scope")],ignore_index=True).to_csv(
        dest/"signed_summary.csv",index=False)
    if axis:
        orientations,by=[],[]
        for scope,p in pd.concat(axis,ignore_index=True).groupby("scope"):
            detail,mean=orient(p)
            by.append(detail.assign(scope=scope))
            orientations.append(mean.assign(scope=scope))
        pd.concat(by,ignore_index=True).to_csv(dest/"orientation_by_file.csv",index=False)
        pd.concat(orientations,ignore_index=True).to_csv(dest/"orientation.csv",index=False)
    x=[]
    for (scope,rate),p in data[data.arm.isin(NAMES)&data.checkpoint.isin((0,STEPS[-1]))].groupby(["scope","rate"]):
        c=p.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert c.index.tolist()==list(range(1,21))
        render(c,{k:v for k,v in NAMES.items() if k in c},dest/f"{scope}_{rate}")
        x.append(c.reset_index().assign(scope=scope,rate=rate))
    pd.concat(x,ignore_index=True).to_csv(dest/"curves.csv",index=False)
    p=list(dest.glob("*.png"))
    assert len(p)==8 and all(Image.open(f).size==(1500,600) for f in p)
    write(dest/"receipt.json",dict(code=sha_file(__file__),fits=proof,decomposition=checks,
        new_native_denoises=0,new_confirmation_opened=0,products={f.name:sha_file(f) for f in dest.iterdir() if f.name!="receipt.json"}))
    keys=["scope","seed_set","checkpoint","arm","reference","effect_pct","file_lo","file_hi","candidate_mse","reference_mse"]
    print(table.query("view=='full' & rate==0 & metric=='mse' & (reference=='full_ensemble' | reference.str.startswith('narrow'))")
          .loc[:,keys].round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",nargs="+",type=int,default=[42])
    main(p.parse_args().seeds)
