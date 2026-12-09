"""Replicate mean tendency using exactly the direct-residual seed-specific slots."""

import pandas as pd
import numpy as np
import torch

from differential_data import Support
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from score_innovation_assay import files, shared_clock
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp

from coverage_data import make_fold, open_pools
from run_tendency import ANCHOR, COVERAGE, DIRECT, HERE, MeanTendency, OUT, STEPS
import train_coverage as trainer


DEST=OUT/"replication"
SEEDS=(42,7,109)
ARM="mean_tendency"


def aggregate(p):
    rows=[]
    q=p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),
               late5=p.mse.where(p.lead.ge(16)))
    for step,g in q.groupby("checkpoint"):
        views=[("full",g),*((f"rate{k}",v) for k,v in g.groupby("rate")),
               *((f"matched{k}",v) for k,v in shared_clock(g).groupby("rate"))]
        for clock,b in views:
            metrics=("mse",) if clock.startswith("matched") else ("mse","first","early5","late5","dynamic","lag1","lag4")
            for seed,r in ((0,b),*b.groupby("seed")):
                f=files(r,["arm"],metrics)
                for m in metrics:
                    w=f[m].unstack("arm")
                    for a,ref in ((ARM,ANCHOR),(ARM,DIRECT),(DIRECT,ANCHOR)):
                        rows.append(dict(checkpoint=step,clock=clock,seed=int(seed),metric=m,arm=a,reference=ref,
                                         **boot(w[[a,ref]],gain)))
    return pd.DataFrame(rows)


def run():
    setup()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    helper=Support()
    data=open_pools(helper)
    trusted(OUT,"leads.csv.gz")
    prepared=pd.read_csv(OUT/"leads.csv.gz")
    all_=[prepared[prepared.arm.isin((ARM,DIRECT,ANCHOR))]]
    trainer.SpatialCorrector=MeanTendency
    for g in sorted(data[4]["meta"].group.unique()):
        mix,held,ledger,meta,_,info=make_fold(data,helper,g)
        base=COVERAGE/str(int(g))
        r=trusted(base,"training_rows.csv")
        trusted(base,"held_rows.csv")
        pd.testing.assert_frame_equal(ledger,pd.read_csv(base/"training_rows.csv"),check_dtype=False)
        pd.testing.assert_frame_equal(meta.reset_index(drop=True),
                      pd.read_csv(base/"held_rows.csv")[list(meta.columns)], check_dtype=False)
        assert r["held_group"]==info["held_group"] and r["old_removals"]==info["old_removals"]
        scale=float(trainer.risk(mix["current"]["target"]-mix["current"]["base"]).mean())
        assert scale==r["fold_scale"]
        for seed in SEEDS[1:]:
            trainer.SEED=seed
            ref=COVERAGE/"replication"/str(seed)/str(int(g))
            ref_r=trusted(ref,"slots.csv")
            plan=pd.read_csv(ref/"slots.csv",header=None).to_numpy()
            assert ref_r["data"]==filestamp(base/"receipt.json") and plan.shape==(384,4)
            dest=DEST/str(seed)/str(int(g))
            v=trainer.fit(mix["mixed"],held,16,plan,scale,STEPS,dest/ARM)
            p=trainer.score(held,meta,STEPS,{ARM:v})
            p.to_csv(dest/"leads.csv.gz",index=False,compression=GZIP)
            previous=pd.read_csv(ref/"leads.csv.gz")
            k=["file","group","origin","boundary","rate","checkpoint","seed","lead"]
            equal=p[p.arm.eq(ANCHOR)].merge(previous[previous.arm.eq(ANCHOR)],on=k,validate="one_to_one")
            assert len(equal)==len(meta)*20*len(STEPS)
            np.testing.assert_allclose(equal.mse_x,equal.mse_y,rtol=8e-7,atol=2e-9)
            save(dest,held_group=int(g),seed=seed,matched_slots=filestamp(ref/"slots.csv"),
                 reference=filestamp(ref/"receipt.json"),new_native_denoises=0,new_confirmation_opened=0)
            all_.extend((p,previous[previous.arm.eq("mixed_w16")].assign(arm=DIRECT)))
            print(g,seed,"mean tendency replicated",flush=True)
    p=pd.concat(all_,ignore_index=True)
    assert len(p)==52*3*20*len(STEPS)*3
    p.to_csv(DEST/"all_leads.csv.gz",index=False,compression=GZIP)
    info=aggregate(p)
    info.to_csv(DEST/"paired.csv",index=False)
    save(DEST,code=filestamp(__file__),source=filestamp(OUT/"receipt.json"),
         frozen_direct_replication=filestamp(COVERAGE/"replication"/"receipt.json"),
         seeds=list(SEEDS),no_tuning=True,new_native_denoises=0,new_confirmation_opened=0)
    print(info.query('checkpoint==384 and clock=="full" and metric=="mse"').round(6).to_string(index=False),flush=True)
    print(info.query('checkpoint==384 and clock=="rate1" and metric=="first"').round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
