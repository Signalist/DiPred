"""Test whether the fixed direct predictor gains independent recurrent residual skill."""
import argparse

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from excitation_data import ROOT
from fit_fixed_coverage_state import ANCHOR,CONTROLS,OUT as FIT,STEPS
from regime_data import CENTER,HISTORY
from score_components import checked,views
from score_coverage import compare
from score_grouped import grouped_bounds
from score_signed_state import exact,signed

OUT=ROOT/"state_score"
BASE=(ANCHOR,CENTER,HISTORY,"native","simple_refit","ordinary_ridge","empirical")
NAMES={"native":"Native DiPred",CENTER:"Released strongest forecast",HISTORY:"Strict history",ANCHOR:"Frozen broad direct forecast",
       "recurrent_signed":"Recurrent signed increment","parallel_signed":"Parallel signed increment",
       "recurrent_magnitude":"Recurrent magnitude control","added_direct":"Added direct increment"}


def score(frame,seed):
    reports=[]
    pairs=tuple(("recurrent_signed",b) for b in CONTROLS if b!="recurrent_signed")+tuple((a,b) for a in CONTROLS for b in BASE)
    for scope,grid in frame.groupby("scope"):
        for view,rows,metrics in views(grid):
            for checkpoint in STEPS:
                q=rows[rows.checkpoint.isin((0,checkpoint))]
                g=q.assign(clock=q.rate,label=q.arm).groupby(["domain","group","file","clock","label"],as_index=False)[list(metrics)].mean()
                have=set(g.label)
                for a,b in pairs:
                    if not {a,b}<=have:
                        continue
                    for m in metrics:
                        ci,n=grouped_bounds(g,m,a,b)
                        for row in compare(g,m,a,b):
                            if row["domain"]!="macro":
                                j=row["rate"]
                                reports.append(dict(seed_set=seed,scope=scope,view=view,checkpoint=checkpoint,arm=a,
                                    reference=b,metric=m,groups=n,group_lo=ci[0,j],group_hi=ci[1,j],**row))
    return reports


def main(seeds):
    outputs,energy,tests=[],[],[]
    receipts,decomposition={},{}
    for seed in seeds:
        f=FIT/str(seed)
        x=checked(f,"physical_leads.csv.gz")
        e=checked(f,"signed_leads.csv.gz")
        outputs.append(x)
        energy.append(e)
        decomposition[str(seed)]=exact(x,e)
        receipts[str(seed)]=sha_file(f/"receipt.json")
        tests.extend(score(x,str(seed)))
    data=pd.concat(outputs,ignore_index=True)
    if len(seeds)>1:
        tests.extend(score(data,"all"))
    where=OUT/("_".join(map(str,seeds)))
    where.mkdir(parents=True,exist_ok=True)
    table=pd.DataFrame(tests)
    table.to_csv(where/"paired.csv",index=False)
    pd.concat([signed(p).assign(scope=s) for s,p in pd.concat(energy,ignore_index=True).groupby("scope")],ignore_index=True
              ).to_csv(where/"signed_summary.csv",index=False)
    plot=[]
    for (scope,rate),p in data[data.arm.isin(NAMES)&data.checkpoint.isin((0,STEPS[-1]))].groupby(["scope","rate"]):
        v=p.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert v.index.tolist()==list(range(1,21))
        render(v,{k:val for k,val in NAMES.items() if k in v},where/f"{scope}_{rate}")
        plot.append(v.reset_index().assign(scope=scope,rate=rate))
    pd.concat(plot,ignore_index=True).to_csv(where/"curves.csv",index=False)
    g=list(where.glob("*.png"))
    assert len(g)==12 and all(Image.open(p).size==(1500,600) for p in g)
    write(where/"receipt.json",dict(code=sha_file(__file__),fits=receipts,decomposition=decomposition,
        new_native_denoises=0,new_confirmation_opened=0,products={p.name:sha_file(p) for p in where.iterdir() if p.name!="receipt.json"}))
    cols=["seed_set","scope","checkpoint","arm","reference","effect_pct","file_lo","file_hi","candidate_mse","reference_mse"]
    print(table.query("rate==0 & view=='full' & metric=='mse' & (arm=='recurrent_signed' | reference==@ANCHOR)")
          .loc[:,cols].round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",nargs="+",type=int,default=[42])
    main(p.parse_args().seeds)
