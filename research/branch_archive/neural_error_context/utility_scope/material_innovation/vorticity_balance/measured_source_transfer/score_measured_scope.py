"""Summarize measured 20-frame original-held point errors, dynamics and signed gain."""

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file, write
from analyze_alignment import render
from fit_measured_scope import ARMS, OUT as FIT, REFERENCE, SEEDS, STEPS
from physical_scores import fit_scores
from regime_data import CENTER, HISTORY
from score_components import checked

ROOT = Path(__file__).resolve().parent
NAMES = {
    "native":"Native DiPred", "simple_refit":"SimpleRes refit", CENTER:"Released native forecast",
    "measured_mean":"Frozen strong measured point", "measured_zero_mean":"Frozen zero-native point",
    "expanded_signed":"Expanded training with signed errors", "expanded_blank":"Expanded training without errors",
    "expanded_motion":"Matched observed motion",
}


def run(seeds):
    result = [FIT/str(s) for s in seeds]
    rows = pd.concat([checked(p,"physical_leads.csv.gz") for p in result],ignore_index=True)
    pairs = [(a,b) for a in ARMS for b in REFERENCE]
    pairs.extend(("expanded_signed",b) for b in ARMS if b!="expanded_signed")
    pairs.extend((a,b) for a,b in (("new_matched_signed","old_matched_signed"),
                                  ("expanded_blank","expanded_motion"),("expanded_motion","expanded_absolute")))
    table=fit_scores(rows,pairs,STEPS)
    dest=ROOT/"measured_score"/"_".join(map(str,seeds))
    dest.mkdir(parents=True,exist_ok=True)
    table.to_csv(dest/"paired.csv",index=False)
    r=rows[rows.arm.isin(NAMES) & rows.checkpoint.isin((0,STEPS[-1]))]
    curves=[]
    for (scope,rate),p in r.groupby(["scope","rate"]):
        leads=p.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert leads.index.tolist()==list(range(1,21))
        render(leads,NAMES,dest/f"{scope}_{rate}")
        curves.append(leads.reset_index().assign(scope=scope,rate=rate))
    c=pd.concat(curves,ignore_index=True)
    c.to_csv(dest/"curves.csv",index=False)
    c.drop(columns="lead").groupby(["scope","rate"]).mean().to_csv(dest/"absolute_mse.csv")
    visuals=sorted(dest.glob("*.png"))
    assert len(visuals)==8 and all(Image.open(p).size==(1500,600) for p in visuals)
    products=(*visuals, *(dest/k for k in ("paired.csv","curves.csv","absolute_mse.csv")))
    write(dest/"receipt.json",dict(code=sha_file(__file__),fits={str(k):sha_file(p/"receipt.json")
          for k,p in zip(seeds,result)},new_native_denoises=0,new_confirmation_opened=0,
          products={p.name:sha_file(p) for p in products}))
    print(table.query("view=='full' & checkpoint==480 & rate==0 & metric=='mse' & arm=='expanded_signed'")[
        ["scope","reference","effect_pct","file_lo","file_hi","group_lo","group_hi"]].round(6).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,choices=SEEDS,nargs="+",default=[42])
    run(p.parse_args().seeds)
