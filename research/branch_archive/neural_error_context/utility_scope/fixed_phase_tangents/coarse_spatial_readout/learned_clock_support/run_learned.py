"""Evaluate cross-fitted causal errors from a learned short forecast."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from differential_data import Support
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from innovation_packets import numeric_inputs
from score_innovation_assay import files, shared_clock
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp

from auxiliary import CUTS, apply, fit, forecast_ff, signed, support_inputs
from clock_support import fill
from coverage_data import make_fold, open_pools
from run_tendency import MeanTendency, OUT as TENDENCY
from spatial_model import haar
import train_coverage as trainer


HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
COVERAGE=trainer.OUT
ALIGNED=HERE.parent/"physical_clock_context"/"results"
STEPS=trainer.STEPS
ARMS=("learned_signed","learned_shifted")
BASE="frozen_spatial"


def inner(table,x,y,v,job):
    groups=sorted(map(int,table.group.unique()))
    split=[set(groups[::2]),set(groups[1::2])]
    predicted=torch.empty_like(y)
    for k,hold in enumerate(split):
        inside=np.flatnonzero(~table.group.isin(hold).to_numpy())
        leave=np.flatnonzero(table.group.isin(hold).to_numpy())
        aux=fit(x,y,table,inside,job/f"inner{k}")
        train_groups=set(map(int,table.group.iloc[inside].unique()))
        assert not train_groups&hold
        predicted[leave]=apply(aux,x[leave])
    final=fit(x,y,table,np.arange(len(table)),job/"outer_issuance")
    return predicted,apply(final,v)


def options(packet,context):
    offset=(context.shape[-2]//4,context.shape[-1]//2)
    shuffled=context.roll(offset,dims=(-2,-1))
    torch.testing.assert_close(context.square().sum((1,3,4)),shuffled.square().sum((1,3,4)),
                               rtol=4e-6,atol=4e-8)
    fields=(context,shuffled)
    return {key:fill(packet,haar(x/packet["scale"])) for key,x in zip(ARMS,fields)}


def aux_points(ym,raw,point,ff,r):
    data={"learned":point,"fforma":ff,"persistence":raw[:,:,:,-1:].expand_as(ym)}
    note=[]
    keys=r[["file","group","origin","rate","boundary"]]
    for key,q in data.items():
        risk=(q-ym).square().mean((2,4,5)).cpu()
        for j,cut in enumerate(CUTS):
            for k in range(4):
                note.append(keys.assign(arm=key,cut=cut,offset=(k+1)*.04,mse=risk[:,j,k].numpy()))
    return pd.concat(note,ignore_index=True)


def eval_results(a):
    q=a.assign(first=a.mse.where(a.lead.eq(1)),early5=a.mse.where(a.lead.le(5)),late5=a.mse.where(a.lead.ge(16)))
    pairs=((ARMS[0],ARMS[1]),(ARMS[0],"former_clock_signed"),(ARMS[0],"mean_empty"),(ARMS[0],BASE),
           ("former_clock_signed","mean_empty"),(ARMS[1],"mean_empty"),("mean_empty",BASE))
    rows=[]
    for step,v in q.groupby("checkpoint"):
        plans=[("full",v),*((f"rate{k}",d) for k,d in v.groupby("rate")),
               *((f"matched{k}",d) for k,d in shared_clock(v).groupby("rate"))]
        for clock,u in plans:
            metrics=("mse",) if clock.startswith("matched") else ("mse","first","early5","late5","dynamic","lag1","lag4")
            f=files(u,["arm"],metrics)
            for target in metrics:
                z=f[target].unstack("arm")
                for arm,ref in pairs:
                    rows.append(dict(checkpoint=step,clock=clock,metric=target,arm=arm,reference=ref,**boot(z[[arm,ref]],gain)))
    return pd.DataFrame(rows)


def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke",action="store_true")
    opts=p.parse_args()
    setup()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    helper=Support()
    data=open_pools(helper)
    raw,_,_=numeric_inputs()
    all_,aux_=[],[]
    for g in sorted(data[4]["meta"].group.unique()):
        pool,held,ledger,meta,ids,_=make_fold(data,helper,g)
        prior=COVERAGE/str(int(g))
        r=trusted(prior,"slots_mixed.csv")
        trusted(prior,"training_rows.csv")
        pd.testing.assert_frame_equal(pd.read_csv(prior/"training_rows.csv"),ledger,check_dtype=False)
        y_scale=float(trainer.risk(pool["current"]["target"]-pool["current"]["base"]).mean())
        assert y_scale==r["fold_scale"]
        train_x=torch.cat((raw["x"][ids["current"]],data[1]["x"][ids["old"]]),dim=0).cuda()
        held_x=raw["x"][ids["held"]].cuda()
        x,y=support_inputs(train_x,torch.as_tensor(ledger.rate.to_numpy(),device="cuda"))
        v,z=support_inputs(held_x,torch.as_tensor(meta.rate.to_numpy(),device="cuda"))
        dest=OUT/str(int(g))
        if opts.smoke:
            f=forecast_ff(helper,v[:2])
            assert f.shape==z[:2].shape
            print("real auxiliary inputs",x.shape,y.shape,v.shape,z.shape,flush=True)
            return
        f,f_held=inner(ledger,x,y,v,dest/"auxiliary")
        ff=forecast_ff(helper,v)
        support_risk=aux_points(z,v,f_held,ff,meta)
        support_risk.to_csv(dest/"observed_auxiliary.csv",index=False)
        opts_train=options(pool["mixed"],signed(y,f))
        opts_test=options(held,signed(z,f_held))
        draw=pd.read_csv(prior/"slots_mixed.csv",header=None).to_numpy()
        trainer.SpatialCorrector=MeanTendency
        fitted={arm:trainer.fit(opts_train[arm],opts_test[arm],16,draw,y_scale,STEPS,dest/arm) for arm in ARMS}
        main=trainer.score(held,meta,STEPS,fitted)
        main.to_csv(dest/"leads.csv.gz",index=False,compression=GZIP)
        m=TENDENCY/str(int(g))
        trusted(m,"leads.csv.gz")
        pp=pd.read_csv(m/"leads.csv.gz")
        other=ALIGNED/str(int(g))/"leads.csv.gz"
        # This reference is incorporated after the aligned-context run is complete.
        trusted(other.parent,other.name)
        old=pd.read_csv(other)
        keys=["file","group","origin","rate","boundary","seed","checkpoint","lead"]
        matched=main[main.arm.eq(BASE)].merge(pp[pp.arm.eq(BASE)],on=keys,validate="one_to_one")
        assert len(matched)==len(meta)*20*len(STEPS)
        np.testing.assert_allclose(matched.mse_x,matched.mse_y,rtol=7e-7,atol=2e-9)
        save(dest,held_group=int(g),reference=filestamp(prior/"receipt.json"),slots=filestamp(prior/"slots_mixed.csv"),
             aux_inputs_strict_prefix=True,field_heads=2,held_windows=len(meta),new_native_denoises=0,new_confirmation_opened=0)
        all_.extend((main,pp[pp.arm.eq("mean_tendency")].assign(arm="mean_empty"),
                     old[old.arm.eq("mean_signed")].assign(arm="former_clock_signed")))
        aux_.append(support_risk)
        print(g,"learned auxiliary and two main readers scored",flush=True)
    a=pd.concat(all_,ignore_index=True)
    assert len(a)==52*20*len(STEPS)*5
    a.to_csv(OUT/"leads.csv.gz",index=False,compression=GZIP)
    z=eval_results(a)
    z.to_csv(OUT/"paired.csv",index=False)
    s=pd.concat(aux_,ignore_index=True).assign(seed=42)
    s.to_csv(OUT/"auxiliary_leads.csv.gz",index=False,compression=GZIP)
    table=files(s,["arm"],("mse",)).mse.unstack("arm")
    pd.DataFrame([dict(arm="learned",reference=k,**boot(table[["learned",k]],gain))
                  for k in ("fforma","persistence")]).to_csv(OUT/"auxiliary_paired.csv",index=False)
    save(OUT,code=filestamp(__file__),auxiliary_code=filestamp(HERE/"auxiliary.py"),
         protocol=filestamp(HERE/"PROTOCOL.md"),coverage=filestamp(COVERAGE/"receipt.json"),
         matched_aligned_context=filestamp(ALIGNED/"receipt.json"),new_native_denoises=0,new_confirmation_opened=0)
    print(z.query('checkpoint==384 and clock=="full" and metric=="mse"')
          [["arm","reference","effect_pct","reynolds_lo","reynolds_hi"]].round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
