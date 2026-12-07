"""Quantify the expanded-source physical query and signed-support interaction."""
import argparse

import numpy as np
import pandas as pd

from acquire_poitiers import sha_file,write
from regime_data import CENTER,HISTORY
from score_components import checked
from score_views import save
from train_expanded_controls import OUT,ROOT


DRAWS=5000
NAMES={"native":"Native DiPred",CENTER:"Released strongest forecast","source_history":"Two-direction source control",
       "expanded_blank":"Ordered Native, no error support","expanded_signed":"Ordered Native, signed support",
       "reverse_signed":"Reversed Native, signed support","history_signed":"History query, signed support",
       "ordered_shift":"Ordered Native, shifted error support"}


def paired_interaction(g,reference,metric):
    nb,ns=f"{reference}_blank",f"{reference}_signed"
    fields=[nb,ns,"expanded_blank","expanded_signed"]
    w=g.pivot(index=["group","file","rate"],columns="arm",values=metric)
    assert not w[fields].isna().any().any()
    w=w.assign(effect=w[ns]-w.expanded_signed-(w[nb]-w.expanded_blank))
    b=w[["effect",nb]].unstack("rate").sort_index()
    assert not b.isna().any().any()
    t=b.to_numpy()
    groupid=b.index.get_level_values("group").to_numpy()
    groups=np.unique(groupid)
    cluster=np.stack([t[groupid==k].sum(0) for k in groups])
    rng=np.random.default_rng(42)
    interval=[]
    for view in (t,cluster):
        ids=rng.integers(len(view),size=(DRAWS,len(view)))
        draw=view[ids].sum(1)
        rate=100*draw[:,:2]/draw[:,2:]
        interval.append(np.quantile(np.column_stack((rate.mean(1),rate)),[.025,.975],axis=0))
    gain=100*t[:,:2].sum(0)/t[:,2:].sum(0)
    return [dict(rate=i,interaction_pp=v,file_lo=interval[0][0,i],file_hi=interval[0][1,i],group_lo=interval[1][0,i],
                 group_hi=interval[1][1,i],files=len(t),groups=len(cluster)) for i,v in enumerate(np.r_[gain.mean(),gain])]


def main(seeds):
    data=[]
    reports={}
    for seed in seeds:
        p=OUT/str(seed)
        data.append(checked(p,"physical_leads.csv.gz"))
        reports[str(seed)]=sha_file(p/"receipt.json")
    p=pd.concat(data,ignore_index=True)
    dest=ROOT/"control_score"/"_".join(map(str,seeds))
    pairs=[(a,b) for a,b in (
        ("expanded_signed","expanded_blank"),("expanded_signed","reverse_signed"),("expanded_signed","history_signed"),
        ("expanded_blank","reverse_blank"),("expanded_blank","history_blank"),("reverse_signed","reverse_blank"),
        ("history_signed","history_blank"),("expanded_signed","ordered_shift"))]
    pairs.extend((a,b) for a in ("expanded_signed","ordered_shift","expanded_blank") for b in
                 (CENTER,"source_history",HISTORY,"native","simple_refit","strong_direct","empirical"))
    table=save(dest,p,pairs,NAMES,dict(kind="factorial",code=sha_file(__file__),fits=reports))
    k=["group","file","rate","arm"]
    masks={"full":p.lead.ge(1),"common":(p.rate.eq(1)&p.lead.mod(2).eq(0))|(p.rate.eq(2)&p.lead.le(10))}
    results=[]
    for view,mask in masks.items():
        q=p[mask&p.arm.isin(("expanded_blank","expanded_signed","history_blank","history_signed","reverse_blank","reverse_signed"))]
        for (scope,step),t in q.groupby(["scope","checkpoint"]):
            metrics=("mse","dynamic","lag1","lag4") if view=="full" else ("mse",)
            frame=t.groupby(k,as_index=False)[list(metrics)].mean()
            for ref in ("history","reverse"):
                for metric in metrics:
                    results.extend(dict(r,view=view,scope=scope,checkpoint=step,reference=ref,metric=metric)
                                   for r in paired_interaction(frame,ref,metric))
    stats=pd.DataFrame(results)
    stats.to_csv(dest/"interaction.csv",index=False)
    write(dest/"interaction_receipt.json",dict(input=sha_file(dest/"receipt.json"),bootstrap_draws=DRAWS,
                                                products={"interaction.csv":sha_file(dest/"interaction.csv")}))
    cols=["scope","arm","reference","effect_pct","file_lo","file_hi"]
    print(table.query("rate==0 & view=='full' & metric=='mse' & checkpoint==480")[cols].round(6).to_string(index=False),flush=True)
    print(stats.query("rate==0 & view=='full' & metric=='mse' & checkpoint==480").round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",nargs="+",type=int,default=[42,7,109])
    main(parser.parse_args().seeds)
