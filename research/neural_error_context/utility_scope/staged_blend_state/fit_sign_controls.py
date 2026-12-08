"""Two energy-preserving controls of the same observed error context."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from blend_data import HERE, load_issued
from blend_state_model import build
from fit_blend import OUT as PRIOR, SEEDS, STEPS, constants, draws, fit_one, score_one
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from fit_phase_order import reflect_pairs
from kinematics_data import digest

OUT=HERE/"sign_controls"
UNSIGNED,REFLECTED="unsigned_components","reflected_support"
ARMS=UNSIGNED,REFLECTED


@torch.no_grad()
def variants(p):
    signed=p.signed.double().sinh()
    reflection=reflect_pairs(signed)
    torch.testing.assert_close(reflection.norm(dim=1),signed.norm(dim=1),atol=2e-9,rtol=2e-8)
    torch.testing.assert_close(reflection.mean(2),signed.mean(2),atol=2e-9,rtol=1e-7)
    assert not torch.equal(reflection,signed)
    scalar=p.signed.abs()
    assert torch.equal(scalar.double().sinh().square(),signed.square())
    return {UNSIGNED:replace(p,signed=scalar),REFLECTED:replace(p,signed=reflection.asinh().to(p.signed.dtype))}


def run(seeds,external):
    rows,raw,stamp=load_issued("source")
    p=build(raw)
    y=raw["y"].cuda()
    source=variants(p)
    if external:
        er,ev,ds=load_issued("development")
        dv=variants(build(ev))
        yy=ev["y"].cuda()
    else:
        er,dv,ds,yy=rows,source,stamp,y
    OUT.mkdir(exist_ok=True)
    for seed in seeds:
        prefix=OUT/str(seed)
        prefix.mkdir(exist_ok=True)
        for fold in ["deployment"] if external else range(4):
            train=np.arange(len(rows)) if external else np.flatnonzero(rows.fold.ne(fold))
            valid=np.arange(len(er)) if external else np.flatnonzero(rows.fold.eq(fold))
            schedule=draws(rows,train,seed)
            w,risk=constants(rows,p,y,train)
            parent=PRIOR/str(seed)/str(fold)
            trusted(parent,"draws.csv.gz")
            expected=pd.read_csv(parent/"draws.csv.gz").source_index.to_numpy().reshape(-1,8)
            assert np.array_equal(schedule,expected)
            folder=prefix/str(fold)
            folder.mkdir(exist_ok=True)
            note=folder/"definition.json"
            write(note,dict(code=digest(Path(__file__)),protocol=digest(HERE/"SIGN_PROTOCOL.md"),
                           recipe=digest(HERE/"blend_state_model.py"),source=stamp,seed=seed,fold=fold,
                           draw=digest(parent/"draws.csv.gz"),loss_scale=risk))
            raw_out,actions,models=[],[],{}
            for arm in ARMS:
                model=folder/arm
                fit_one(model,source[arm],y,w,schedule,"signed",seed,digest(note))
                traces,terms=[],[]
                for s in STEPS:
                    score_one(traces,terms,er,dv[arm],yy,valid,"signed",s,seed,model)
                raw_out.append(pd.DataFrame(traces).assign(arm=arm))
                actions.append(pd.concat(terms,ignore_index=True).assign(arm=arm))
                models[arm]=digest(model/"receipt.json")
                print(seed,fold,arm,"complete",flush=True)
            pd.concat(raw_out,ignore_index=True).to_csv(folder/"physical_leads.csv.gz",index=False,compression=GZIP)
            pd.concat(actions,ignore_index=True).to_csv(folder/"actions.csv.gz",index=False,compression=GZIP)
            save(folder,definition=digest(note),fit=models,seed=seed,fold=fold,updates=2*len(schedule),
                 evaluated=ds,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds",nargs="+",choices=SEEDS,type=int,default=list(SEEDS))
    cli.add_argument("--deployment",action="store_true")
    opts=cli.parse_args()
    setup()
    run(opts.seeds,opts.deployment)
