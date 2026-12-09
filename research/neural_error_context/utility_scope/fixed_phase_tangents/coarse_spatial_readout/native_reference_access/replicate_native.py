"""Replicate both backbone-access controls at the prespecified seeds."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from coverage_data import make_fold, open_pools
from differential_data import Support
from field_data import fixed_space
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from innovation_assay import long_rows, measures
from stage_refinement_fields import filestamp
import train_coverage as baseline


HERE=Path(__file__).resolve().parent
ROOT=HERE/"results"
OUT=ROOT/"replication"
SEEDS=(42,7,109)
spec=spec_from_file_location("native_reference_ablation",HERE/"ablate_native.py")
assert spec is not None and spec.loader is not None
experiment=module_from_spec(spec)
spec.loader.exec_module(experiment)


def run():
    setup()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    support=Support()
    sources=open_pools(support)
    old_meta,old,_,_,now,_=sources
    history_now=now["references"]["frozen_history_spatial"].cuda()
    trusted(ROOT,"leads.csv.gz")
    anchor=pd.read_csv(ROOT/"leads.csv.gz")
    tags=("mixed_w16","inherited_native","strict_history","frozen_spatial","frozen_history")
    score=[anchor[anchor.arm.isin(tags)]]
    for group in sorted(now["meta"].group.unique()):
        pools,held,ledger,rows,selection,info=make_fold(sources,support,group)
        group=int(group)
        first=baseline.OUT/str(group)
        receipt=trusted(first,"training_rows.csv")
        pd.testing.assert_frame_equal(pd.read_csv(first/"training_rows.csv"),ledger,check_dtype=False)
        scale=float(baseline.risk(pools["current"]["target"]-pools["current"]["base"]).mean())
        assert scale==receipt["fold_scale"]
        old_i=selection["old"]
        out_i=selection["held"]
        historic=old["history_endpoint"][old_i].cuda()
        old_fields=fixed_space(old["x"][old_i].cuda(),historic,old_meta.iloc[old_i].reset_index(drop=True),
                               "history_endpoint",truth=old["y"][old_i].cuda())
        train_h=torch.cat((history_now[selection["current"]],old_fields))
        eval_h=history_now[out_i]
        stages={"inherited_native":(experiment.hidden_native(pools["mixed"]),experiment.hidden_native(held)),
                "strict_history":(experiment.hidden_native(pools["mixed"],train_h),experiment.hidden_native(held,eval_h))}
        y,b=held["target"].cpu(),held["base"].cpu()
        mask=torch.ones_like(y[:,:1])
        refs=anchor[anchor.group.eq(group)&anchor.arm.eq("frozen_history")]
        for seed in SEEDS[1:]:
            baseline.SEED=seed
            prior=baseline.OUT/"replication"/str(seed)/str(group)
            trusted(prior,"slots.csv")
            trusted(prior,"leads.csv.gz")
            draws=baseline.slots(ledger,baseline.STEPS)["mixed"]
            np.testing.assert_array_equal(draws,pd.read_csv(prior/"slots.csv",header=None).to_numpy())
            folder=OUT/str(seed)/str(group)
            known=pd.read_csv(prior/"leads.csv.gz")
            result=[known,refs.assign(seed=seed)]
            for arm,(train,test) in stages.items():
                pred=experiment.core.fit(train,test,arm,draws,scale,baseline.STEPS,folder/arm)
                for step,p in pred.items():
                    item=long_rows(rows,seed,"replicated_native_reference",arm,measures(y,p,mask,b,p-b))
                    result.append(item.assign(checkpoint=step))
            df=pd.concat(result,ignore_index=True)
            assert not df.duplicated(experiment.core.KEYS+["arm"]).any()
            df.to_csv(folder/"leads.csv.gz",index=False,compression=GZIP)
            save(folder,seed=seed,training=info,base_seed_match=filestamp(prior/"receipt.json"),
                 main_coords=filestamp(ROOT/str(group)/"receipt.json"),new_native_denoises=0,new_confirmation_opened=0)
            score.append(df)
            print(seed,group,"matched access refits complete",flush=True)
    raw=pd.concat(score,ignore_index=True)
    assert len(raw)==52*20*2*len(SEEDS)*len(tags)
    raw.to_csv(OUT/"leads.csv.gz",index=False,compression=GZIP)
    both=[experiment.compare(raw).assign(seed=0)]
    both.extend(experiment.compare(q).assign(seed=s) for s,q in raw.groupby("seed"))
    all_=pd.concat(both,ignore_index=True)
    all_.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=filestamp(__file__),ablation_code=filestamp(experiment.__file__),seed42=filestamp(ROOT/"receipt.json"),
         seeds=list(SEEDS),updates=7*len(SEEDS[1:])*2*baseline.STEPS[-1],new_native_denoises=0,new_confirmation_opened=0)
    print(all_.query('checkpoint==384 and clock=="full" and metric=="mse" and arm=="mixed_w16"').round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
