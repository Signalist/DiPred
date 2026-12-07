"""Matched direct, motion-state and gradient-cut controls on identical mixed-source draws."""

import argparse
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
import fit_direct_control as instant
from fit_horizon_state import open_cache,save_receipt
from fit_joint_modalities import numeric
from fit_measured_scope import with_columns
from fit_medium_transfer import OUT as CORE,ROOT,STEPS,load_fold,numerically_issued,records
import fit_private as private
from initial_inputs import fields,sources
from medium_matching import ordered_draws,pair_windows,summarize
from ridge_data import FOLDS
from run_innovations import read_json
from score_components import checked
from score_external import GZIP

OUT=ROOT/"controls"
ARMS=("immediate_query","recurrent_motion","recurrent_stop")


def run(seed):
    p,groups,extra,trace=sources()
    bank=fields((*p.values(),extra))
    seen=open_cache()
    panels,encoding,source,settled,data=numeric()
    n_initial=numerically_issued()
    base=CORE/str(seed)
    known=checked(base,"source_matches.csv")
    checked(base,"physical_leads.csv.gz")
    local=OUT/str(seed)
    local.mkdir(exist_ok=True,parents=True)
    freeze=local/"definition.json"
    spec=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"CONTROL_PROTOCOL.md"),fit=sha_file(base/"receipt.json"),
              measured=trace,numerical=data,arms=list(ARMS),seed=seed,steps=list(STEPS))
    if not freeze.exists():
        write(freeze,spec)
    assert read_json(freeze)==spec
    instant.STEPS=STEPS
    private.STEPS=STEPS
    rows,fits=[],{}
    for f,g in enumerate(FOLDS):
        a,b,targets=load_fold(f,g,(p,groups,extra,bank,seen),(panels,encoding,source,settled,n_initial))
        pairs,table=pair_windows(summarize(a.data),summarize(b.data),f)
        reference=known[known.fold.eq(f)].reset_index(drop=True)
        abs_diff=(table.window_match_cost-reference.window_match_cost).abs().max()
        labels=["group","measured_file","numerical_file","measured_boundary","numerical_boundary"]
        assert abs_diff<1e-8 and table[labels].equals(reference[labels])
        number=len(a.data["rows"])
        order=ordered_draws(pairs,number,STEPS[-1],seed+f)["mixed"]
        q=base/f"mixed/{f}/recurrent_seed"
        assert order==read_json(q/"order.json")
        inputs=tuple(torch.cat((x,y)) for x,y in zip(a.features(),b.features()))
        truth=torch.cat((a.data["y"],b.data["y"]))
        point=torch.cat((a.base(),b.base()))
        cues=[(w,w.features()) for w in targets]
        for arm in ARMS:
            key=f"{f}/{arm}"
            path=local/key
            path.mkdir(exist_ok=True,parents=True)
            direct=arm=="immediate_query"
            if direct:
                instant.optimize(path,inputs,point,truth,order,seed,sha_file(freeze))
            else:
                private.train(path,inputs,point,truth,order,arm,seed,sha_file(freeze))
            assert read_json(path/"receipt.json")["parameters"]==read_json(q/"receipt.json")["parameters"]
            fits[key]=sha_file(path/"receipt.json")
            for step in STEPS:
                model=None if direct else private.load(path,step)
                for pack,test in cues:
                    before=pack.base().cpu()
                    delta=instant.test(path,test,step) if direct else private.predict(model,test,arm)[0]
                    value=before+delta
                    assert torch.equal(value[:,:,0],before[:,:,0])
                    records(rows,pack,f,"mixed_"+arm,step,seed,value)
            print(seed,f,arm,"mixed-coverage mechanism control scored",flush=True)
    raw=with_columns(pd.DataFrame(rows))
    keys=["scope","file","rate","boundary","arm","checkpoint"]
    assert not raw.duplicated(keys+["lead"]).any() and raw.groupby(keys).lead.nunique().eq(20).all()
    raw.to_csv(local/"physical_leads.csv.gz",index=False,compression=GZIP)
    save_receipt(local,"receipt.json",definition=sha_file(freeze),fits=fits,updates=len(fits)*STEPS[-1],
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    run(p.parse_args().seed)
