"""Compare physically matched auxiliary context on the two stronger residual readers."""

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

from clock_support import ARMS, CUTS, GRID, causality, contexts, fill, pairs, prepare
from coverage_data import make_fold, open_pools
from run_tendency import MeanTendency, OUT as TENDENCY
from spatial_model import SpatialCorrector
import train_coverage as trainer


HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
COVERAGE=trainer.OUT
STEPS=trainer.STEPS
READERS={"direct":SpatialCorrector,"mean":MeanTendency}
BASES={"direct":"direct_empty","mean":"mean_empty"}


def build(loaded,helper):
    om,old,_,_,current,_=loaded
    raw,m,_=numeric_inputs()
    assert m.file.tolist()==current["meta"].file.tolist()
    assert m.origin.tolist()==current["meta"].origin.tolist()
    held_frames=raw["x"].cuda()
    old_frames=old["x"].cuda()
    rate=torch.as_tensor(m.rate.to_numpy(),device="cuda")
    old_rate=torch.as_tensor(om.rate.to_numpy(),device="cuda")
    ctx=prepare(held_frames,rate,helper)
    old_ctx=prepare(old_frames,old_rate,helper)
    causality(held_frames[:2],rate[:2],helper)
    pairs_1=pairs(held_frames,rate,m,ctx[0])
    pairs_2=pairs(old_frames,old_rate,om,old_ctx[0])
    assert len(pairs_1)==26 and len(pairs_2)==112
    note=dict(current_pairs=len(pairs_1),older_pairs=len(pairs_2),
              max_absolute_aligned_difference=max(v[-1] for v in pairs_1+pairs_2))
    return ctx,old_ctx,note


def analysis(p):
    q=p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),late5=p.mse.where(p.lead.ge(16)))
    rows=[]
    cases=[*((reader+"_signed",f"{reader}_{mode}") for reader in READERS for mode in ("empty","shifted","observed")),
           *((f"{reader}_{mode}","frozen_spatial") for reader in READERS for mode in (*ARMS,"empty")),
           ("direct_signed","direct_index_signed"),("mean_signed","direct_signed"),
           ("mean_signed","direct_empty"),("mean_observed","mean_empty"),("direct_observed","direct_empty")]
    for step,v in q.groupby("checkpoint"):
        plans=[("full",v),*((f"rate{k}",z) for k,z in v.groupby("rate")),
               *((f"matched{k}",z) for k,z in shared_clock(v).groupby("rate"))]
        for clock,d in plans:
            metrics=("mse",) if clock.startswith("matched") else ("mse","first","early5","late5","dynamic","lag1","lag4")
            f=files(d,["arm"],metrics)
            for metric in metrics:
                r=f[metric].unstack("arm")
                for a,b in cases:
                    rows.append(dict(checkpoint=step,clock=clock,metric=metric,arm=a,reference=b,**boot(r[[a,b]],gain)))
    return pd.DataFrame(rows).drop_duplicates()


def reference(g,samples,raw):
    prior=COVERAGE/str(int(g))
    line=trusted(prior,"leads.csv.gz")
    direct=pd.read_csv(prior/"leads.csv.gz")
    tendency=TENDENCY/str(int(g))
    trusted(tendency,"leads.csv.gz")
    mean=pd.read_csv(tendency/"leads.csv.gz")
    variant=COVERAGE/"error_context"/str(int(g))
    trusted(variant,"leads.csv.gz")
    v=pd.read_csv(variant/"leads.csv.gz")
    keys=["group","file","boundary","origin","rate","seed","checkpoint","lead"]
    a=raw[raw.arm.eq("frozen_spatial")]
    for old in (direct,mean,v):
        table=a.merge(old[old.arm.eq("frozen_spatial")],on=keys,validate="one_to_one")
        assert len(table)==len(samples)*20*len(STEPS)
        np.testing.assert_allclose(table.mse_x,table.mse_y,rtol=7e-7,atol=2e-9)
    return (direct[direct.arm.eq("mixed_w16")].assign(arm="direct_empty"),
            mean[mean.arm.eq("mean_tendency")].assign(arm="mean_empty"),
            v[v.arm.eq("signed_support")].assign(arm="direct_index_signed"))


def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke",action="store_true")
    cfg=p.parse_args()
    setup()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    helper=Support()
    loaded=open_pools(helper)
    new,anchor,pairing=build(loaded,helper)
    summary=[]
    for g in sorted(loaded[4]["meta"].group.unique()):
        pools,held,ledger,meta,index,info=make_fold(loaded,helper,g)
        prior=COVERAGE/str(int(g))
        ref=trusted(prior,"training_rows.csv")
        pd.testing.assert_frame_equal(ledger,pd.read_csv(prior/"training_rows.csv"),check_dtype=False)
        trusted(prior,"slots_mixed.csv")
        train_idx=index["current"]
        tr=tuple(torch.cat((a[train_idx],b[index["old"]]),dim=0) for a,b in zip(new,anchor))
        val=tuple(u[index["held"]] for u in new)
        c,units=contexts(tr,val,pools["mixed"],held)
        scale=float(trainer.risk(pools["current"]["target"]-pools["current"]["base"]).mean())
        assert scale==ref["fold_scale"]
        order=pd.read_csv(prior/"slots_mixed.csv",header=None).to_numpy()
        assert order.shape==(384,4)
        dest=None if cfg.smoke else OUT/str(int(g))
        steps=(6,) if cfg.smoke else STEPS
        trained={}
        for variant in ARMS:
            x=fill(pools["mixed"],c["train"][variant])
            y=fill(held,c["held"][variant])
            torch.testing.assert_close(x["query"][:,:48],pools["mixed"]["query"][:,:48],rtol=0,atol=0)
            for label,architecture in READERS.items():
                name=f"{label}_{variant}"
                trainer.SpatialCorrector=architecture
                trained[name]=trainer.fit(x,y,16,order[:steps[-1]],scale,steps,None if dest is None else dest/name)
                print(g,name,"trained",flush=True)
        table=trainer.score(held,meta,steps,trained)
        if cfg.smoke:
            assert table.groupby(["file","origin","rate","arm"]).lead.nunique().eq(20).all()
            print("physical context smoke passed",pairing,flush=True)
            return
        table.to_csv(dest/"leads.csv.gz",index=False,compression=GZIP)
        others=reference(g,meta,table)
        save(dest,held_group=int(g),slots=filestamp(prior/"slots_mixed.csv"),
             coverage=filestamp(prior/"receipt.json"),mean_reference=filestamp(TENDENCY/str(int(g))/"receipt.json"),
             raw_rms_multiplier=units.cpu().flatten().tolist(),held_windows=len(meta),
             held_group_excluded=int(g) not in set(ledger.group),
             new_native_denoises=0,new_confirmation_opened=0)
        summary.extend((table,*others))
    all_=pd.concat(summary,ignore_index=True)
    assert len(all_)==52*20*len(STEPS)*10
    all_.to_csv(OUT/"leads.csv.gz",index=False,compression=GZIP)
    result=analysis(all_)
    result.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=filestamp(__file__),support_code=filestamp(HERE/"clock_support.py"),
         protocol=filestamp(HERE/"PROTOCOL.md"),pairing=pairing,
         cutoffs=list(CUTS),observed_offsets_seconds=list(GRID),real_causal_tap_check_passed=True,
         new_native_denoises=0,new_confirmation_opened=0)
    z=result.query('clock=="full" and metric=="mse" and checkpoint==384')
    print(z[["arm","reference","effect_pct","reynolds_lo","reynolds_hi"]].round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
