"""Replicate prespecified credit or parallel treatment against the locked same-seed models."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from coverage_data import make_fold, open_pools
from differential_data import Support
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from innovation_assay import long_rows, measures
from stage_refinement_fields import filestamp
import train_coverage as control


HERE=Path(__file__).resolve().parent
spec=spec_from_file_location("mixed_readout_credit",HERE/"fit_credit.py")
assert spec is not None and spec.loader is not None
trial=module_from_spec(spec)
spec.loader.exec_module(trial)

SEEDS=(42,7,109)


def refit(method):
    setup()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    helper=Support()
    data=open_pools(helper)
    parent=trial.OUT/method
    trusted(parent,"leads.csv.gz")
    first=pd.read_csv(parent/"leads.csv.gz")
    first=first[first.arm.isin((method,"mixed_w16","frozen_spatial"))]
    root=parent/"replication"
    pieces=[first]
    for group in sorted(data[4]["meta"].group.unique()):
        pools,held,ledger,meta,_,identity=make_fold(data,helper,group)
        group=int(group)
        first_fit=control.OUT/str(group)
        lookup=trusted(first_fit,"training_rows.csv")
        pd.testing.assert_frame_equal(pd.read_csv(first_fit/"training_rows.csv"),ledger,check_dtype=False)
        scale=float(control.risk(pools["current"]["target"]-pools["current"]["base"]).mean())
        assert scale==lookup["fold_scale"]
        b,y=held["base"].cpu(),held["target"].cpu()
        mask=torch.ones_like(y[:,:1])
        for seed in SEEDS[1:]:
            control.SEED=seed
            known=control.OUT/"replication"/str(seed)/str(group)
            trusted(known,"slots.csv")
            trusted(known,"leads.csv.gz")
            draws=control.slots(ledger,control.STEPS)["mixed"]
            np.testing.assert_array_equal(draws,pd.read_csv(known/"slots.csv",header=None).to_numpy())
            assert (draws[:,:2]<len(pools["current"]["base"])).all()
            dest=root/str(seed)/str(group)
            predictions=trial.fit(pools["mixed"],held,method,draws,scale,control.STEPS,dest/"model")
            old=pd.read_csv(known/"leads.csv.gz")
            frozen=old[old.arm.eq("frozen_spatial")]
            for step in control.STEPS:
                anchor=long_rows(meta,seed,"replication","frozen_spatial",measures(y,b,mask,b,b-b)).assign(checkpoint=step)
                q=anchor.merge(frozen,on=trial.KEYS,validate="one_to_one")
                assert len(q)==len(anchor)
                np.testing.assert_allclose(q.mse_x,q.mse_y,atol=2e-9,rtol=5e-6)
            outputs=[long_rows(meta,seed,"replication",method,measures(y,p,mask,b,p-b)).assign(checkpoint=step)
                     for step,p in predictions.items()]
            scored=pd.concat((old,*outputs),ignore_index=True)
            assert not scored.duplicated(trial.KEYS+["arm"]).any()
            scored.to_csv(dest/"leads.csv.gz",index=False,compression=GZIP)
            save(dest,method=method,seed=seed,data=identity,matched_source=filestamp(known/"receipt.json"),
                 new_confirmation_opened=0,new_native_denoises=0)
            pieces.append(scored)
            print(method,seed,group,"completed",flush=True)
    table=pd.concat(pieces,ignore_index=True)
    assert len(table)==52*20*2*3*3 and not table.duplicated(trial.KEYS+["arm","seed"]).any()
    table.to_csv(root/"leads.csv.gz",index=False,compression=GZIP)
    average=trial.paired(table,method).assign(seed=0)
    separate=pd.concat([trial.paired(q,method).assign(seed=s) for s,q in table.groupby("seed")],ignore_index=True)
    all_scores=pd.concat((average,separate),ignore_index=True)
    all_scores.to_csv(root/"paired.csv",index=False)
    save(root,method=method,seeds=list(SEEDS),code=filestamp(__file__),fit_code=filestamp(trial.__file__),
         parent=filestamp(parent/"receipt.json"),updates=7*len(SEEDS[1:])*control.STEPS[-1],
         new_confirmation_opened=0,new_native_denoises=0)
    print(all_scores.query('checkpoint==384 and clock=="full" and metric=="mse"').round(6).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method",choices=trial.METHODS)
    refit(parser.parse_args().method)
