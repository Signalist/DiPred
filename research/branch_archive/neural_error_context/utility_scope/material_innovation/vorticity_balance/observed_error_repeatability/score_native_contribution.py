"""Score paired physical contribution from Native and a matched strict-history refit."""
import argparse

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from native_contribution import ARMS,OUT,ROOT
from regime_data import CENTER,HISTORY
from score_components import checked
from score_orthogonal_confidence import comparisons


NAMES={"native":"Native DiPred",CENTER:"Released strongest forecast",HISTORY:"Strict history",
       "full_direct":"Native-aware broad correction","history_query":"Native-aware center with history query",
       "strict_history_direct":"Matched correction without Native"}


def main(seeds):
    data=[]
    hashes={}
    for seed in seeds:
        here=OUT/str(seed)
        data.append(checked(here,"physical_leads.csv.gz"))
        hashes[str(seed)]=sha_file(here/"receipt.json")
    records=pd.concat(data,ignore_index=True)
    where=ROOT/"native_score"/"_".join(map(str,seeds))
    where.mkdir(parents=True,exist_ok=True)
    pairs=[(a,b) for a in ARMS for b in (CENTER,HISTORY,"native","simple_refit","strong_direct","empirical")]
    pairs.extend((a,b) for a,b in (("full_direct","history_query"),("full_direct","strict_history_direct"),("history_query","strict_history_direct")))
    result=comparisons(records,pairs)
    result.to_csv(where/"paired.csv",index=False)
    curves=[]
    for (scope,rate),q in records[records.arm.isin(NAMES)&records.checkpoint.isin((0,480))].groupby(["scope","rate"]):
        p=q.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert p.index.tolist()==list(range(1,21))
        render(p,{k:v for k,v in NAMES.items() if k in p},where/f"{scope}_{rate}")
        curves.append(p.reset_index().assign(scope=scope,rate=rate))
    pd.concat(curves,ignore_index=True).to_csv(where/"curves.csv",index=False)
    imgs=list(where.glob("*.png"))
    assert len(imgs)==16 and all(Image.open(f).size==(1500,600) for f in imgs)
    write(where/"receipt.json",dict(code=sha_file(__file__),fit=hashes,new_native_denoises=0,new_confirmation_opened=0,
                                    products={p.name:sha_file(p) for p in where.iterdir() if p.name!="receipt.json"}))
    cols=["scope","checkpoint","arm","reference","effect_pct","file_lo","file_hi","group_lo","group_hi"]
    tab=result.query("rate==0 & view=='full' & metric=='mse' & checkpoint==480")
    print(tab[tab.reference.isin((CENTER,"history_query","strict_history_direct"))][cols].round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",nargs="+",type=int,default=[42])
    main(parser.parse_args().seeds)
