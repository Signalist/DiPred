"""Replicate the prespecified mixed width-16 candidate with two new training seeds."""

import numpy as np
import pandas as pd
import torch

from differential_data import Support
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from score_innovation_assay import files, shared_clock
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp

from coverage_data import make_fold, open_pools
import train_coverage as run


OUT=run.OUT/"replication"
NAME="mixed_w16"
REF="frozen_spatial"
SEEDS=(42,7,109)


def summarize(data):
    rows=[]
    d=data.assign(first=data.mse.where(data.lead.eq(1)),early5=data.mse.where(data.lead.le(5)),
                  late5=data.mse.where(data.lead.ge(16)))
    for step,p in d.groupby("checkpoint"):
        plan=[("full",p),*((f"rate{k}",v) for k,v in p.groupby("rate")),
              *((f"matched{k}",v) for k,v in shared_clock(p).groupby("rate"))]
        for clock,q in plan:
            metrics=("mse",) if clock.startswith("matched") else ("mse","first","early5","late5","dynamic","lag1","lag4")
            for seed,r in ((0,q),*q.groupby("seed")):
                f=files(r,["arm"],metrics)
                for metric in metrics:
                    result=boot(f[metric].unstack("arm")[[NAME,REF]],gain)
                    rows.append(dict(checkpoint=step,clock=clock,metric=metric,seed=int(seed),**result))
    return pd.DataFrame(rows)


def main():
    setup()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    helper=Support()
    cache=open_pools(helper)
    results=[]
    for g in sorted(cache[4]["meta"].group.unique()):
        q,held,ledger,meta,_,info=make_fold(cache,helper,g)
        old=run.OUT/str(int(g))
        r=trusted(old,"training_rows.csv")
        pd.testing.assert_frame_equal(pd.read_csv(old/"training_rows.csv"),ledger,check_dtype=False)
        scale=float(run.risk(q["current"]["target"]-q["current"]["base"]).mean())
        assert scale==r["fold_scale"] and info["held_group"]==r["held_group"]
        first=pd.read_csv(old/"leads.csv.gz")
        results.append(first[first.arm.isin((REF,NAME))])
        for seed in SEEDS[1:]:
            run.SEED=seed
            dest=OUT/str(seed)/str(int(g))
            order=run.slots(ledger,run.STEPS)["mixed"]
            outcomes=run.fit(q["mixed"],held,16,order,scale,run.STEPS,dest/NAME)
            raw=run.score(held,meta,run.STEPS,{NAME:outcomes})
            base=raw[raw.arm.eq(REF)]
            known=first[first.arm.eq(REF)]
            keys=["file","group","origin","boundary","rate","checkpoint","lead"]
            parity=base.merge(known,on=keys,validate="one_to_one")
            assert len(parity)==len(base)==len(known)
            np.testing.assert_allclose(parity.mse_x,parity.mse_y,rtol=8e-7,atol=2e-9)
            raw.to_csv(dest/"leads.csv.gz",index=False,compression=GZIP)
            pd.DataFrame(order).to_csv(dest/"slots.csv",index=False,header=False)
            save(dest,seed=seed,held_group=int(g),data=filestamp(old/"receipt.json"),
                 source_groups_exclude_held=True,held_windows=len(meta),new_native_denoises=0,new_confirmation_opened=0)
            results.append(raw)
            print(g,seed,"replicated",flush=True)
    raw=pd.concat(results,ignore_index=True)
    assert len(raw)==52*len(SEEDS)*len(run.STEPS)*2*20
    paired=summarize(raw)
    paired.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=filestamp(__file__),source=filestamp(run.OUT/"receipt.json"),
         seeds=list(SEEDS),model=NAME,no_tuning=True,new_native_denoises=0,new_confirmation_opened=0)
    print(paired.query('clock=="full" and metric=="mse"').round(6).to_string(index=False),flush=True)
    print(paired.query('clock=="rate1" and metric=="first" and checkpoint==384').round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    main()
