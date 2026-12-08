"""Score the newly issued anchor predictions at exact common physical target times."""

import numpy as np
import pandas as pd
import torch

from fit_anchor import OUT as FIT, SEEDS
from fit_phase import GZIP, save
from fit_second_query import OUT as QUERY
from issue_anchor import HERE, data
from kinematics_data import digest
from score_anchor import read
from score_phase import pairs
from audit_exact_originals import draws, interval
from fit_coverage import OUT as REP

OUT=HERE/"common_clock"
DOMAIN="numerical_cylinder"
PAIR=["file","raw_boundary"]
KEEP=("history_learned","equal_learned","native_free","observation_only","scalar_mix",
      "history_pair_free","scaled_history_pair_free","native_free_motion")
COMPARE=("history_learned","equal_learned","observation_only","scaled_history_pair_free","native_free_motion","scalar_mix")


def actual_windows():
    base=read(REP,"physical_leads.csv.gz")
    anchor=base[(base.seed==42)&base.domain.eq(DOMAIN)&base.arm.eq("early_axis_scalar")&base.lead.eq(1)&base.checkpoint.eq(480)]
    names=["file","rate","input_sha256","raw_boundary","dt"]
    r,y,identity=data("development")
    match=r.reset_index(names="index").merge(anchor[names],on=["file","rate","input_sha256"],validate="one_to_one")
    tables={i:match[match.rate.eq(i)].set_index(PAIR).sort_index() for i in (1,2)}
    a,b=(tables[i] for i in (1,2))
    assert a.index.equals(b.index) and len(a)==30 and (2*a.dt==b.dt).all()
    i,j=(k["index"].to_numpy() for k in (a,b))
    assert torch.equal(y["x"][i,:,-1],y["x"][j,:,-1])
    assert torch.equal(y["y"][i,:,1::2],y["y"][j,:,:10])
    return match[names],identity


def main():
    OUT.mkdir(exist_ok=True)
    meta,identity=actual_windows()
    preds=[]
    for seed in SEEDS:
        for root in (FIT,QUERY):
            path=root/str(seed)/"deployment"/"development"
            fs=read(path,"physical_leads.csv.gz")
            filt=fs.domain.eq(DOMAIN)&fs.arm.isin(KEEP)&fs.checkpoint.eq(480)
            cols=["file","rate","input_sha256","seed","arm","lead","mse"]
            preds.append(fs.loc[filt,cols])
    raw=pd.concat(preds,ignore_index=True)
    keep=raw.rate.eq(1)&raw.lead.mod(2).eq(0)|raw.rate.eq(2)&raw.lead.le(10)
    scoped=raw[keep].merge(meta,on=["file","rate","input_sha256"],validate="many_to_one")
    scoped["physical_lead"]=(scoped.lead*scoped.rate//2).astype(int)
    scoped["time"]=scoped.lead*scoped.dt
    assert scoped.groupby(["file","raw_boundary","seed","arm","rate"]).physical_lead.nunique().eq(10).all()
    scoped.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    sample=scoped.groupby(["file","arm","seed","rate"]).mse.mean().reset_index()
    mean=sample.groupby(["file","arm","rate"]).mse.mean().reset_index().assign(seed="mean_seed")
    measures=pd.concat((sample.assign(seed=lambda x:x.seed.astype(str)),mean),ignore_index=True)
    measures.to_csv(OUT/"files.csv",index=False)
    curves=scoped.groupby(["file","rate","arm","seed","physical_lead","time"]).mse.mean().groupby(level=[0,1,2,4,5]).mean()
    curves.groupby(level=[1,2,3,4]).mean().reset_index().to_csv(OUT/"curves.csv",index=False)
    rng=np.random.default_rng(38412)
    result=[]
    for (seed,rate),f in measures.groupby(["seed","rate"]):
        a=f.set_index(["arm","file"])
        candidate=a.xs("native_free",level=0)
        for ref in COMPARE:
            r=a.xs(ref,level=0)
            assert candidate.index.equals(r.index)
            p=pairs(candidate,r,"mse",rng)
            if seed=="mean_seed":
                p["group_lo"],p["group_hi"]=interval(candidate.mse.to_numpy(),r.mse.to_numpy(),*draws(len(candidate)))
            result.append(dict(rate=rate,seed=seed,arm="native_free",ref=ref,**p))
    tbl=pd.DataFrame(result)
    tbl.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=digest(HERE/"common_clock.py"),development=identity,paired_boundaries=30,shared_physical_leads=10,
         new_native_denoises=0,new_confirmation_opened=0)
    print(tbl.query('seed=="mean_seed"').round(5).to_string(index=False))


if __name__=="__main__":
    main()
