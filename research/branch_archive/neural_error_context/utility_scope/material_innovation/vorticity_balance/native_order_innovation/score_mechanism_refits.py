"""Score refits on physical trajectory MSE with the least-squares source controls."""
import argparse

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from fit_group_gradients import ARMS as GRADIENT_ARMS,OUT as GRADIENT
from fit_larger_sources import ARMS as LARGER_ARMS,OUT as LARGER
from fit_support_routing import ARMS as ROUTING_ARMS,OUT as ROUTING
from physical_delay_correction import ARMS as DELAY_ARMS,OUT as DELAY,ROOT
from regime_data import CENTER,HISTORY
from score_components import checked
from score_orthogonal_confidence import comparisons


MODES={
    "gradient": (GRADIENT,GRADIENT_ARMS,"reynolds_projection",{
        "average_gradient":"Average physical gradient",
        "reynolds_projection":"Projected Reynolds gradients",
        "mixed_projection":"Projected mixed-group gradients",
    }),
    "larger": (LARGER,LARGER_ARMS,"expanded_signed",{
        "current_blank":"Current coverage without signed support",
        "current_signed":"Current coverage with signed support",
        "expanded_blank":"Expanded coverage without signed support",
        "expanded_signed":"Expanded coverage with signed support",
    }),
    "routing": (ROUTING,ROUTING_ARMS,"adaptive_signed",{
        "adaptive_signed":"Verified signed support effect",
        "source_only":"Source-only neural gate",
        "adaptive_shift":"Shifted support effect",
        "adaptive_power":"Unsigned support effect",
    }),
    "delay": (DELAY,DELAY_ARMS,"physical_signed",{
        "physical_signed":"Physical-lag signed support",
        "frame_signed":"Frame-lag signed support",
        "swapped_signed":"Swapped cadence lags",
        "physical_power":"Physical lags with unsigned support",
        "physical_history":"Physical lags with history query",
    }),
}


def main(kind,seeds):
    source,arms,main_,names=MODES[kind]
    data=[]
    fits={}
    for seed in seeds:
        p=source/str(seed)
        data.append(checked(p,"physical_leads.csv.gz"))
        fits[str(seed)]=sha_file(p/"receipt.json")
    raw=pd.concat(data,ignore_index=True)
    dest=ROOT/f"{kind}_score"/"_".join(map(str,seeds))
    dest.mkdir(parents=True,exist_ok=True)
    refs=(CENTER,HISTORY,"source_history","source_base","full_direct","strict_history_direct","native","simple_refit","strong_direct","empirical")
    pairs=[(a,b) for a in arms for b in refs]
    pairs.extend((main_,a) for a in arms if a!=main_)
    if kind=="larger":
        pairs.extend((("expanded_blank","current_blank"),("current_signed","current_blank")))
    table=comparisons(raw,pairs)
    table.to_csv(dest/"paired.csv",index=False)
    names=dict(names,**{"native":"Native DiPred",CENTER:"Released strongest forecast","source_history":"Two-direction source control"})
    curves=[]
    for (scope,rate),p in raw[raw.arm.isin(names)&raw.checkpoint.isin((0,480))].groupby(["scope","rate"]):
        frame=p.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert frame.index.tolist()==list(range(1,21))
        render(frame,{k:v for k,v in names.items() if k in frame},dest/f"{scope}_{rate}")
        curves.append(frame.reset_index().assign(scope=scope,rate=rate))
    pd.concat(curves,ignore_index=True).to_csv(dest/"curves.csv",index=False)
    imgs=list(dest.glob("*.png"))
    assert len(imgs)==16 and all(Image.open(f).size==(1500,600) for f in imgs)
    write(dest/"receipt.json",dict(code=sha_file(__file__),fits=fits,new_native_denoises=0,new_confirmation_opened=0,
                                    products={f.name:sha_file(f) for f in dest.iterdir() if f.name!="receipt.json"}))
    q=table.query("rate==0 & metric=='mse' & checkpoint==480 & arm==@main_")
    cols=["scope","view","reference","effect_pct","file_lo","file_hi","group_lo","group_hi"]
    if kind=="larger":
        q=pd.concat((q,table.query("rate==0 & metric=='mse' & checkpoint==480 & arm=='expanded_blank' & reference=='current_blank'")))
    print(q[q.reference.isin((*arms,CENTER,"source_history"))][cols].round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind",choices=sorted(MODES))
    cli.add_argument("--seeds",nargs="+",type=int,default=[42])
    a=cli.parse_args()
    main(a.kind,a.seeds)
