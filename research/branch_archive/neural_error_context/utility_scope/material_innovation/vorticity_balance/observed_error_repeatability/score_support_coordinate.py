"""Score matched input and state controls for the fitted observation-coordinate operator."""
import argparse

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from coverage_directions import ROOT_OUT as DIRECTION_FITS
from regime_data import CENTER,HISTORY
from score_components import checked
from score_orthogonal_confidence import comparisons
from support_coordinate_operator import ARMS,OUT,ROOT


NAMES={
    "native":"Native DiPred",CENTER:"Released strongest forecast",HISTORY:"Strict history",
    "signed":"Observed fitted coordinates","direct":"Equal-budget direct correction",
    "power":"Unsigned support","source_history":"Two-direction source-fit control",
}


def main(seeds):
    all_data,proof=[],{}
    for seed in seeds:
        p=OUT/str(seed)
        d=DIRECTION_FITS/str(seed)
        data=checked(p,"physical_leads.csv.gz")
        old=checked(d,"physical_leads.csv.gz")
        all_data.extend((data,old[old.arm.isin(("source_base","source_history"))].assign(checkpoint=0)))
        proof[str(seed)]=dict(model=sha_file(p/"receipt.json"),direction=sha_file(d/"receipt.json"))
    data=pd.concat(all_data,ignore_index=True)
    where=ROOT/"operator_score"/"_".join(map(str,seeds))
    where.mkdir(parents=True,exist_ok=True)
    refs=(CENTER,HISTORY,"native","simple_refit","strong_direct","empirical","source_history","source_base","frozen_broad_field")
    pairs=[(a,b) for a in ARMS for b in refs]
    pairs.extend(("signed",b) for b in ARMS if b!="signed")
    result=comparisons(data,pairs)
    result.to_csv(where/"paired.csv",index=False)
    curves=[]
    held=data[data.arm.isin(NAMES)&data.checkpoint.isin((0,480))]
    for (scope,rate),p in held.groupby(["scope","rate"]):
        z=p.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert z.index.tolist()==list(range(1,21))
        render(z,{k:v for k,v in NAMES.items() if k in z},where/f"{scope}_{rate}")
        curves.append(z.reset_index().assign(scope=scope,rate=rate))
    pd.concat(curves,ignore_index=True).to_csv(where/"curves.csv",index=False)
    images=list(where.glob("*.png"))
    assert len(images)==16 and all(Image.open(f).size==(1500,600) for f in images)
    write(where/"receipt.json",dict(code=sha_file(__file__),fit=proof,new_native_denoises=0,new_confirmation_opened=0,
                                    products={p.name:sha_file(p) for p in where.iterdir() if p.name!="receipt.json"}))
    cols=["scope","checkpoint","arm","reference","effect_pct","file_lo","file_hi"]
    tab=result.query("rate==0 & view=='full' & metric=='mse' & arm=='signed'")
    print(tab[tab.reference.isin(("source_history",CENTER,"power","shifted","direct"))][cols]
          .round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",nargs="+",type=int,default=[42])
    main(parser.parse_args().seeds)
