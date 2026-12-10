"""Fit two physical-time decoders with the recorded displacement-model slots."""

from pathlib import Path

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
from spatial_model import SpatialCorrector
import train_coverage as trainer


HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
COVERAGE=trainer.OUT
STEPS=trainer.STEPS
ARMS=("integrated_tendency","mean_tendency")
ANCHOR="frozen_spatial"
DIRECT="direct_residual"


class IntegratedTendency(SpatialCorrector):
    def forward(self,q,scale,recurrent):
        velocity,hidden=super().forward(q,scale,recurrent)
        dt=q[:,-1:,:1,:1,:1]*.1
        return velocity.cumsum(dim=2)*dt,hidden


class MeanTendency(SpatialCorrector):
    def forward(self,q,scale,recurrent):
        velocity,hidden=super().forward(q,scale,recurrent)
        elapsed=q[:,-2:-1,:,:1,:1]*q[:,-1:,:1,:1,:1]*2
        return velocity*elapsed,hidden


def assess(p):
    rows=[]
    metrics=("mse","first","early5","late5","dynamic","mean_field","lag1","lag4")
    p=p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),
               late5=p.mse.where(p.lead.ge(16)))
    for step,q in p.groupby("checkpoint"):
        views=[("full",q),*((f"rate{k}",v) for k,v in q.groupby("rate")),
               *((f"matched{k}",v) for k,v in shared_clock(q).groupby("rate"))]
        for clock,batch in views:
            fields=("mse",) if clock.startswith("matched") else metrics
            by_file=files(batch,["arm"],fields)
            for name in fields:
                w=by_file[name].unstack("arm")
                for a,b in ((ARMS[0],ANCHOR),(ARMS[0],DIRECT),(ARMS[0],ARMS[1]),
                            (ARMS[1],ANCHOR),(ARMS[1],DIRECT),(DIRECT,ANCHOR)):
                    rows.append(dict(checkpoint=step,clock=clock,arm=a,reference=b,metric=name,**boot(w[[a,b]],gain)))
    return pd.DataFrame(rows)


@torch.no_grad()
def check_first(pack):
    a=IntegratedTendency().cuda()
    b=MeanTendency().cuda()
    a.read.bias.uniform_(-.02,.02)
    b.load_state_dict(a.state_dict())
    q=pack["query"][:2]
    scale=pack["scale"][:2]
    assert set(q[:,-1,0,0,0].cpu().numpy()) <= {.5,1.}
    assert (q[:,-2,0,0,0]==.05).all()
    x,_=a(q,scale,True)
    y,_=b(q,scale,True)
    torch.testing.assert_close(x[:,:,:1],y[:,:,:1],rtol=1e-6,atol=1e-9)
    return float((x[:,:,:1]-y[:,:,:1]).abs().max())


def run():
    setup()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    helper=Support()
    data=open_pools(helper)
    collect=[]
    for g in sorted(data[4]["meta"].group.unique()):
        pools,held,ledger,query,_,info=make_fold(data,helper,g)
        prior=COVERAGE/str(int(g))
        r=trusted(prior,"held_rows.csv")
        trusted(prior,"training_rows.csv")
        trusted(prior,"slots_mixed.csv")
        pd.testing.assert_frame_equal(ledger,pd.read_csv(prior/"training_rows.csv"),check_dtype=False)
        pd.testing.assert_frame_equal(query.reset_index(drop=True),
                        pd.read_csv(prior/"held_rows.csv")[list(query.columns)],check_dtype=False)
        assert info["held_group"]==r["held_group"] and info["old_removals"]==r["old_removals"]
        draw=pd.read_csv(prior/"slots_mixed.csv",header=None).to_numpy()
        scale=float(trainer.risk(pools["current"]["target"]-pools["current"]["base"]).mean())
        assert scale==r["fold_scale"] and draw.shape==(384,4)
        first=check_first(held)
        job=OUT/str(int(g))
        points={}
        for name,arch in zip(ARMS,(IntegratedTendency,MeanTendency)):
            trainer.SpatialCorrector=arch
            points[name]=trainer.fit(pools["mixed"],held,16,draw,scale,STEPS,job/name)
            print(g,name,"trained",flush=True)
        q=trainer.score(held,query,STEPS,points)
        q.to_csv(job/"leads.csv.gz",index=False,compression=GZIP)
        old=pd.read_csv(prior/"leads.csv.gz")
        k=["group","file","rate","origin","boundary","seed","checkpoint","lead"]
        frozen=q[q.arm.eq(ANCHOR)].merge(old[old.arm.eq(ANCHOR)],on=k,validate="one_to_one")
        assert len(frozen)==len(query)*20*len(STEPS)
        np.testing.assert_allclose(frozen.mse_x,frozen.mse_y,rtol=6e-7,atol=2e-9)
        save(job,held_group=int(g),source=filestamp(prior/"receipt.json"),slots=filestamp(prior/"slots_mixed.csv"),
             first_output_max_difference=first,same_training_data=True,held_windows=len(query),
             new_native_denoises=0,new_confirmation_opened=0)
        collect.extend((q,old[old.arm.eq("mixed_w16")].assign(arm=DIRECT)))
    final=pd.concat(collect,ignore_index=True)
    assert len(final)==52*20*len(STEPS)*4
    metrics=assess(final)
    metrics.to_csv(OUT/"paired.csv",index=False)
    final.to_csv(OUT/"leads.csv.gz",index=False,compression=GZIP)
    save(OUT,code=filestamp(__file__),protocol=filestamp(HERE/"PROTOCOL.md"),
         source=filestamp(COVERAGE/"receipt.json"),held_groups=len(collect)//2,seed=42,
         new_native_denoises=0,new_confirmation_opened=0)
    print(metrics.query('clock=="full" and metric=="mse"').round(6).to_string(index=False),flush=True)
    print(metrics.query('checkpoint==384 and clock=="rate1" and metric=="first"').round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
