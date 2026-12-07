"""Paired difference in coverage gain with and without Native, normalized consistently."""
import numpy as np
import pandas as pd

from acquire_poitiers import sha_file,write
from coverage_native_factorial import OUT
from score_components import checked
from score_orthogonal_confidence import comparisons


SEEDS=(42,7,109)
DRAWS=5000
ARMS=("full_broad","full_narrow","strict_broad","strict_narrow")


def interaction(p,metric,seed):
    files=p.groupby(["group","file","rate","arm"],as_index=False)[metric].mean()
    paired=files.pivot(index=["group","file","rate"],columns="arm",values=metric)
    assert not paired[list(ARMS)].isna().any().any()
    paired=paired.assign(delta=paired.full_narrow-paired.full_broad-(paired.strict_narrow-paired.strict_broad))
    wide=paired[["delta","strict_narrow"]].unstack("rate").sort_index()
    assert not wide.isna().any().any()
    coordinates=wide.to_numpy()
    rng=np.random.default_rng(seed)
    units=wide.index.get_level_values("group").to_numpy()
    groups=np.unique(units)
    group_sums=np.stack([coordinates[units==g].sum(0) for g in groups])
    draws=[]
    for support in (coordinates,group_sums):
        take=rng.integers(len(support),size=(DRAWS,len(support)))
        sampled=support[take].sum(1)
        gains=100*sampled[:,:2]/sampled[:,2:]
        draws.append(np.quantile(np.column_stack((gains.mean(1),gains)),[.025,.975],axis=0))
    exact=100*coordinates[:,:2].sum(0)/coordinates[:,2:].sum(0)
    suffix=np.r_[exact.mean(),exact]
    return [dict(rate=i,interaction_pp=value,orig_lo=draws[0][0,i],orig_hi=draws[0][1,i],group_lo=draws[1][0,i],
                 group_hi=draws[1][1,i],files=len(files.file.unique()),groups=len(groups)) for i,value in enumerate(suffix)]


def main():
    receipts={str(seed):sha_file(OUT/str(seed)/"receipt.json") for seed in SEEDS}
    p=pd.concat([checked(OUT/str(seed),"physical_leads.csv.gz") for seed in SEEDS],ignore_index=True)
    out=OUT/"score"
    out.mkdir(parents=True,exist_ok=True)
    contrasts=(("full_broad","full_narrow"),("strict_broad","strict_narrow"),("full_broad","strict_broad"),("full_narrow","strict_narrow"))
    comparisons(p,contrasts).to_csv(out/"paired.csv",index=False)
    effects=[]
    for (scope,step),q in p.groupby(["scope","checkpoint"]):
        for metric in ("mse","dynamic","lag1","lag4"):
            effects.extend(dict(x,scope=scope,checkpoint=step,metric=metric) for x in interaction(q,metric,42))
    y=pd.DataFrame(effects)
    y.to_csv(out/"interaction.csv",index=False)
    write(out/"receipt.json",dict(code=sha_file(__file__),fits=receipts,draws=DRAWS,new_native_denoises=0,new_confirmation_opened=0,
                                  products={f.name:sha_file(f) for f in out.iterdir() if f.name!="receipt.json"}))
    print(y.query("rate==0 & checkpoint==480 & metric=='mse'").round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    main()
