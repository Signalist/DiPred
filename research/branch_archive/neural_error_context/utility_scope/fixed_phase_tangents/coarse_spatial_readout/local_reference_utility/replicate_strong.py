"""Replicate the measured strong-reference direct controls with a fixed upstream anchor."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from differential_data import Support
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from innovation_assay import long_rows, measures
from stage_refinement_fields import filestamp
import train_coverage as baseline
import train_local_reference as original
import strong_measured as trial
from reference_data import ids_allowed, measured


HERE=Path(__file__).resolve().parent
ROOT=trial.OUT
OUT=ROOT/"replication"
SEEDS=(42,7,109)


def run():
    setup()
    torch.set_num_threads(4)
    helper=Support()
    packs=measured()
    catalogue=trial.joined(packs)
    proof=trusted(trial.OOF,"nested_groups.csv")
    cache=Path(os.environ.get("DIPRED_CONTROLLED_TRANSFER_CACHE","/tmp/dipred-controlled-transfer-v1"))
    f=cache/proof["pack"]
    assert filestamp(f)==proof["pack_sha256"]
    data=torch.load(f,map_location="cpu",weights_only=True)
    assert data["definition"]==proof["definition"]
    trusted(ROOT,"leads.csv.gz")
    prior=pd.read_csv(ROOT/"leads.csv.gz")
    all_=[prior]
    for j,item in enumerate(data["folds"]):
        source=trial.packet(item["source"],item["source_issue"],catalogue)
        held=trial.packet(item["outer"],item["outer_issue"],packs[item["scope"]])
        indices,drop=ids_allowed(source,held)
        assert len(indices)==len(source.obs)
        train=original.features(source,helper)
        valid=original.features(held,helper)
        future=source.target.cuda()
        scale=float(original.physical(train["anchor"],future)[0].mean())
        meta=held.meta[trial.KEYS]
        frozen=prior[prior.scope.eq(item["scope"])&~prior.arm.isin((*trial.MODES,"mixed_direct_motion"))]
        frozen=frozen.merge(meta,on=trial.KEYS,validate="many_to_one")
        assert frozen[frozen.arm.eq("frozen_direct")].shape[0]==len(held.obs)*len(trial.STEPS)*20
        for s in SEEDS[1:]:
            folder=OUT/str(s)/str(j)
            original.SEED=s
            ranks=baseline.draws(source.meta,s,trial.STEPS[-1])
            reference=trial.MOTION.parent/str(s)
            trusted(reference,"physical_leads.csv.gz")
            large=pd.read_csv(reference/"physical_leads.csv.gz")
            motion=large[large.arm.eq("mixed_direct_motion")&large.checkpoint.eq(480)].merge(meta,on=trial.KEYS,validate="many_to_one")
            assert len(motion)==len(held.obs)*20
            estimates=[frozen.assign(seed=s)]
            for variant in trial.MODES:
                q=trial.with_context(train,variant)
                original.fit("parallel_direct",q,future,ranks,scale,folder/variant,trial.STEPS)
                pack=trial.with_context(valid,variant)
                model=original.LocalCorrector("parallel_direct").cuda().eval()
                for step in trial.STEPS:
                    p=folder/variant
                    trusted(p,f"step{step}.pt")
                    model.load_state_dict(torch.load(p/f"step{step}.pt",map_location="cpu",weights_only=True))
                    y=held.target
                    estimate=original.snapshot(model,pack,y)
                    stats=measures(y,estimate,torch.ones_like(y[:,:1]),held.anchor,estimate-held.anchor)
                    estimates.append(long_rows(held.meta,s,item["scope"],variant,stats).assign(checkpoint=step))
            estimates.extend(motion.assign(checkpoint=step) for step in trial.STEPS)
            scores=pd.concat(estimates,ignore_index=True)
            keys=["scope","file","group","boundary","rate","lead","arm","checkpoint","seed"]
            assert not scores.duplicated(keys).any()
            scores.to_csv(folder/"leads.csv.gz",compression=GZIP,index=False)
            pd.DataFrame(ranks).to_csv(folder/"draws.csv",index=False,header=False)
            save(folder,seed=s,fold=j,updates=len(trial.MODES)*trial.STEPS[-1],held_windows=len(held.obs),
                 groups=sorted(map(int,held.meta.group.unique())),source_groups=sorted(map(int,source.meta.group.unique())),
                 parent=filestamp(ROOT/str(j)/"receipt.json"),upstream=proof["pack_sha256"],
                 overlap_removals=drop,new_native_denoises=0,new_confirmation_opened=0)
            all_.append(scores)
            print(j,s,item["scope"],"replicated",flush=True)
    rows=pd.concat(all_,ignore_index=True)
    assert rows.groupby(["scope","file","group","boundary","rate","checkpoint","arm","seed"]).lead.nunique().eq(20).all()
    rows.to_csv(OUT/"leads.csv.gz",compression=GZIP,index=False)
    scores=pd.concat([trial.summarize(rows).assign(seed=0),
                      *[trial.summarize(p).assign(seed=s) for s,p in rows.groupby("seed")]],ignore_index=True)
    scores.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=filestamp(__file__),seeds=list(SEEDS),parent=filestamp(ROOT/"receipt.json"),
         common_upstream=proof["pack_sha256"],updates=4*len(trial.MODES)*len(SEEDS[1:])*trial.STEPS[-1],
         new_native_denoises=0,new_confirmation_opened=0)
    print(scores.query('checkpoint==384 and clock=="full" and metric=="mse" and seed==0').round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
