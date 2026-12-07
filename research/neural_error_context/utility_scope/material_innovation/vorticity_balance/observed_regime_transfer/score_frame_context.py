"""Report field risks and matched comparisons for the local-coordinate experiment."""
import argparse

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from fit_frame_context import OUT as FIT,STEPS
from frame_context import ARMS
from regime_data import CENTER,HISTORY,ROOT
from score_components import checked,views
from score_coverage import compare
from score_external import METRICS
from score_grouped import grouped_bounds
from score_signed_state import exact,signed

OUT=ROOT/"frame_score"
NAMES={CENTER:"Released DiPred course",HISTORY:"Strict history","native":"Native DiPred",
       "world_signed":"World-unit signed","local_scalar_signed":"Scalar scaling","flow_signed":"Flow-aligned signed",
       "flow_magnitude":"Flow-aligned magnitude","flow_mismatch":"Flow-aligned mismatch"}
REF=(CENTER,HISTORY,"native","simple_refit","strong_direct","ordinary_ridge","empirical","released_blend")
PAIR=(("local_scalar_signed","world_signed"),*(("flow_signed",a) for a in ARMS if a!="flow_signed"),
      *((a,b) for a in ARMS for b in REF))


def risk(frame,label):
    result=[]
    for view,table,metrics in views(frame):
        for step in STEPS:
            q=table[table.checkpoint.isin((0,step))]
            g=q.assign(clock=q.rate,label=q.arm).groupby(["domain","group","file","clock","label"],as_index=False)[list(metrics)].mean()
            for a,b in PAIR:
                for m in metrics:
                    ci,n=grouped_bounds(g,m,a,b)
                    for r in compare(g,m,a,b):
                        if r["domain"]!="macro":
                            k=r["rate"]
                            result.append(dict(seed_set=label,view=view,checkpoint=step,arm=a,reference=b,metric=m,
                                groups=n,group_lo=ci[0,k],group_hi=ci[1,k],**r))
    return result


def main(seeds):
    checks,manifest={},{}
    a,b,pairs=[],[],[]
    for seed in seeds:
        folder=FIT/str(seed)
        p=checked(folder,"physical_leads.csv.gz")
        e=checked(folder,"signed_leads.csv.gz")
        a.append(p)
        b.append(e)
        checks[str(seed)]=exact(p,e)
        manifest[str(seed)]=sha_file(folder/"receipt.json")
        pairs.extend(risk(p,str(seed)))
    data=pd.concat(a,ignore_index=True)
    if len(seeds)>1:
        pairs.extend(risk(data,"all"))
    dest=OUT/("_".join(map(str,seeds)))
    dest.mkdir(parents=True,exist_ok=True)
    score=pd.DataFrame(pairs)
    score.to_csv(dest/"paired.csv",index=False)
    signed(pd.concat(b,ignore_index=True)).to_csv(dest/"signed_summary.csv",index=False)
    data.groupby(["file","group","checkpoint","arm","seed","rate"],as_index=False)[list(METRICS)].mean().to_csv(
        dest/"file_scores.csv",index=False)
    charts=[]
    for rate,p in data[data.checkpoint.isin((0,STEPS[-1])) & data.arm.isin(NAMES)].groupby("rate"):
        v=p.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert v.index.tolist()==list(range(1,21))
        render(v,NAMES,dest/f"frame_rate{rate}")
        charts.append(v.reset_index().assign(rate=rate))
    pd.concat(charts,ignore_index=True).to_csv(dest/"curves.csv",index=False)
    imgs=list(dest.glob("*.png"))
    assert len(imgs)==4 and all(Image.open(f).size==(1500,600) for f in imgs)
    write(dest/"receipt.json",dict(code=sha_file(__file__),fits=manifest,decomposition=checks,new_native_denoises=0,
        new_confirmation_opened=0,products={p.name:sha_file(p) for p in dest.iterdir() if p.name!="receipt.json"}))
    cols=["seed_set","checkpoint","arm","reference","rate","effect_pct","file_lo","file_hi","candidate_mse","reference_mse"]
    print(score.query("view=='full' & metric=='mse' & (arm=='flow_signed' or reference=='full_ensemble')")[cols]
          .round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    opt=argparse.ArgumentParser(description=__doc__)
    opt.add_argument("--seeds",nargs="+",type=int,default=[42])
    main(opt.parse_args().seeds)
