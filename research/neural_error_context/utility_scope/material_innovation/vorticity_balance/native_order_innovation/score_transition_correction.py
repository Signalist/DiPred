"""Compare two matched zero-mean parameterizations and the observed support controls."""
import argparse

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from fit_transition_correction import MODES,OUT,ROOT
from regime_data import CENTER,HISTORY
from score_components import checked
from score_orthogonal_confidence import comparisons


NAMES={"native":"Native DiPred",CENTER:"Released strongest forecast",HISTORY:"Strict history",
       "ordered_signed":"Transition correction","ordered_power":"Unsigned support",
       "direct_centered":"Centered direct correction","reversed_signed":"Reversed query",
       "history_signed":"Strict-history explicit query","source_history":"Two-direction source control"}


def main(seeds):
    data=[]
    proofs={}
    for seed in seeds:
        p=OUT/str(seed)
        data.append(checked(p,"physical_leads.csv.gz"))
        proofs[str(seed)]=sha_file(p/"receipt.json")
    p=pd.concat(data,ignore_index=True)
    dest=ROOT/"transition_score"/"_".join(map(str,seeds))
    dest.mkdir(parents=True,exist_ok=True)
    refs=(CENTER,HISTORY,"source_history","source_base","native","simple_refit","strong_direct","empirical","full_direct")
    pairs=[(a,b) for a in MODES for b in refs]
    pairs.extend(("ordered_signed",b) for b in MODES if b!="ordered_signed")
    result=comparisons(p,pairs)
    result.to_csv(dest/"paired.csv",index=False)
    records=[]
    for (scope,rate),q in p[p.arm.isin(NAMES)&p.checkpoint.isin((0,480))].groupby(["scope","rate"]):
        curve=q.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert curve.index.tolist()==list(range(1,21))
        render(curve,{a:b for a,b in NAMES.items() if a in curve},dest/f"{scope}_{rate}")
        records.append(curve.reset_index().assign(scope=scope,rate=rate))
    pd.concat(records,ignore_index=True).to_csv(dest/"curves.csv",index=False)
    images=list(dest.glob("*.png"))
    assert len(images)==16 and all(Image.open(a).size==(1500,600) for a in images)
    write(dest/"receipt.json",dict(code=sha_file(__file__),fits=proofs,new_native_denoises=0,new_confirmation_opened=0,
                                    products={f.name:sha_file(f) for f in dest.iterdir() if f.name!="receipt.json"}))
    q=result.query("rate==0 & view=='full' & metric=='mse' & arm=='ordered_signed'")
    cols=["scope","checkpoint","reference","effect_pct","file_lo","file_hi","group_lo","group_hi"]
    print(q[q.reference.isin((CENTER,"source_history","direct_centered","ordered_power","reversed_signed","history_signed"))][cols]
          .round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",nargs="+",default=[42],type=int)
    main(parser.parse_args().seeds)
