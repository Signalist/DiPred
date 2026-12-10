"""Replicate the preselected fine-grid Native contrast across two more seeds."""

import argparse
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from episode_data import Support
from fit_band_state import STEPS
from fit_complement import fit, load, predict
from fit_complement_native import ARM, lawful
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP

ROOT=Path(__file__).resolve().parent
VARIANTS=("no_explicit_native","complement_native")


def run(seed):
    torch.backends.cuda.matmul.allow_tf32=False
    data=MatchedWindows()
    helper=Support()
    reference=ROOT/f"frequency_complement/{seed}"
    screen=ROOT/"frequency_complement/native_diagnostic"
    out=ROOT/f"frequency_complement/native_{seed}"
    out.mkdir(parents=True,exist_ok=True)
    definition=out/"definition.json"
    identity=dict(code=sha_file(__file__),baseline=sha_file(reference/"receipt.json"),
                  initial_screen=sha_file(screen/"receipt.json"),seed=seed,variants=list(VARIANTS),
                  cutoffs="same source-only folds as the frozen spectrum audit",provenance=data.provenance)
    if not definition.exists():
        write(definition,identity)
    assert read_json(definition)==identity
    rows,fits=[],{}
    for f,_ in enumerate(FOLDS):
        a,b,panels,_,_,cutoff,*_=data.fold(f)
        registered=reference/f"{f}/mixed/{ARM}"
        assert sha_file(registered/"receipt.json")==read_json(reference/"receipt.json")["fits"][f"{f}/mixed/{ARM}"]
        order=read_json(registered/"order.json")
        assert len(order)==STEPS[-1]
        base,y=tuple(torch.cat((x,z)) for x,z in ((a.base(),b.base()),(a.data["y"],b.data["y"])))
        for variant in VARIANTS:
            key=f"{f}/{variant}"
            path=out/key
            path.mkdir(parents=True,exist_ok=True)
            fit_cues=tuple(torch.cat((x,z)) for x,z in zip(lawful(a,cutoff,helper,variant),lawful(b,cutoff,helper,variant)))
            held=[(p,lawful(p,cutoff,helper,variant)) for p in panels]
            fit(path,fit_cues,base,y,order,ARM,cutoff,seed,sha_file(definition),held,False)
            fits[key]=sha_file(path/"receipt.json")
            for step in STEPS:
                model=load(path,step,cutoff)
                for target,inputs in held:
                    fixed=target.base().cpu()
                    result=fixed+predict(model,inputs,ARM)
                    assert torch.equal(fixed[:,:,0],result[:,:,0])
                    records(rows,target,f,variant,step,seed,result)
            print("repeated fine-grid Native control",seed,f,variant,flush=True)
    score=with_columns(pd.DataFrame(rows))
    group=["scope","file","rate","boundary","arm","checkpoint","seed"]
    assert not score.duplicated(group+["lead"]).any() and score.groupby(group).lead.nunique().eq(20).all()
    score.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    save_receipt(out,"receipt.json",definition=sha_file(definition),fits=fits,updates=len(fits)*STEPS[-1],
                 new_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=(7,109),required=True)
    run(parser.parse_args().seed)
