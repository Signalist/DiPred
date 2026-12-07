"""Score stage- and time-matched refits of one fixed released forecast."""
import argparse

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from fit_native_order import MODES,OUT,ROOT
from regime_data import CENTER,HISTORY
from score_components import checked
from score_orthogonal_confidence import comparisons


NAMES={"native":"Native DiPred",CENTER:"Released strongest forecast",HISTORY:"Strict history",
       "full_direct":"Original explicit Native query","history_query":"History query",
       "reversed":"Reversed Native query","reflected":"Energy-matched reflected query","mean":"Mean-only Native query"}


def main(seeds):
    data=[]
    receipt={}
    for seed in seeds:
        p=OUT/str(seed)
        data.append(checked(p,"physical_leads.csv.gz"))
        receipt[str(seed)]=sha_file(p/"receipt.json")
    p=pd.concat(data,ignore_index=True)
    where=ROOT/"score"/"_".join(map(str,seeds))
    where.mkdir(parents=True,exist_ok=True)
    pairs=[("full_direct",name) for name in (*MODES,CENTER,HISTORY,"history_query","strict_history_direct","native","simple_refit","strong_direct","empirical")]
    pairs.extend((name,b) for name in MODES for b in (CENTER,"history_query"))
    table=comparisons(p,pairs)
    table.to_csv(where/"paired.csv",index=False)
    curves=[]
    for (scope,rate),t in p[p.arm.isin(NAMES)&p.checkpoint.isin((0,480))].groupby(["scope","rate"]):
        frame=t.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert frame.index.tolist()==list(range(1,21))
        render(frame,{k:v for k,v in NAMES.items() if k in frame},where/f"{scope}_{rate}")
        curves.append(frame.reset_index().assign(scope=scope,rate=rate))
    pd.concat(curves,ignore_index=True).to_csv(where/"curves.csv",index=False)
    images=list(where.glob("*.png"))
    assert len(images)==16 and all(Image.open(f).size==(1500,600) for f in images)
    write(where/"receipt.json",dict(code=sha_file(__file__),fits=receipt,new_native_denoises=0,new_confirmation_opened=0,
                                    products={f.name:sha_file(f) for f in where.iterdir() if f.name!="receipt.json"}))
    selected=table.query("rate==0 & view=='full' & metric=='mse' & checkpoint==480 & arm=='full_direct'")
    cols=["scope","reference","effect_pct","file_lo","file_hi","group_lo","group_hi"]
    print(selected[selected.reference.isin((*MODES,CENTER,"history_query"))][cols].round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds",nargs="+",type=int,default=[42])
    main(cli.parse_args().seeds)
