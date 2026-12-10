"""Retrain the Native timing control after expanding source member coverage."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from context_data import SEEDS, SIGNED
from cross_members import METRICS
from fit_dynamic import setup
from fit_members import HERE, STAGES, source_bank
from fit_phase import GZIP, output_rows, package, points, save, training, trusted
from fit_regime_coverage import load_source_model
from kinematics_data import digest
from phase_corrector import predict
from score_phase import pairs

OUT = HERE/"phase_audit"
ARM = "shifted_phase"


def fit(seed,src,fields,held,fixed,identity):
    old = HERE/f"fits_{seed}"
    for f in ("draws.csv.gz","physical_leads.csv.gz"):
        trusted(old,f)
    draw = pd.read_csv(old/"draws.csv.gz").query('design=="expanded_full"').source_index.to_numpy().reshape(-1,8)
    root = OUT/str(seed)
    root.mkdir(exist_ok=True)
    spec = root/"definition.json"
    write(spec,dict(seed=seed,code=digest(Path(__file__)),protocol=digest(HERE/"PHASE_AUDIT.md"),data=identity,
                    fit=digest(old/"receipt.json"),draws=digest(old/"draws.csv.gz")))
    anchor = fixed["anchor"]
    train = package(fields,src,anchor)
    torch.testing.assert_close(train.phase[ARM],train.phase[SIGNED].roll(7,dims=2),rtol=0,atol=0)
    held_features = [(rows,bank,package(bank,rows,anchor)) for rows,bank in held]
    y = fields["y"].cuda()
    scales = y.new_tensor([fixed["fixed_risk"][k] for k in src.domain])
    folder = root/"trained"
    training(folder,train,y,scales,draw,ARM,seed,digest(spec),STAGES)
    raw = []
    for stage in STAGES:
        net = load_source_model(folder,train.shared.shape[1],stage)
        for rows,bank,pack in held_features:
            point = predict(net,pack,ARM).cpu()
            output_rows(raw,rows,ARM,stage,seed,point,bank["y"],bank[anchor])
    test = pd.DataFrame(raw)
    test.to_csv(root/"physical_leads.csv.gz",index=False,compression=GZIP)
    reference = pd.read_csv(old/"physical_leads.csv.gz",low_memory=False).query('side=="expanded_full" and arm==@SIGNED')
    windows = pd.concat((points(test),points(reference)),ignore_index=True)
    windows.to_csv(root/"windows.csv.gz",index=False,compression=GZIP)
    save(root,definition=digest(spec),fit=digest(folder/"receipt.json"),new_native_denoises=0,new_confirmation_opened=0)
    print(seed,ARM,flush=True)
    return windows


def score(table):
    rng = np.random.default_rng(52831)
    keys = ["domain","panel","checkpoint","seed"]
    out = []
    for key,t in pd.concat([table.assign(seed=table.seed.astype(str)),table.assign(seed="mean_seed")]).groupby(keys):
        q = {k:d.groupby("file")[list(METRICS)].mean() for k,d in t.groupby("arm")}
        assert q[SIGNED].index.equals(q[ARM].index)
        for metric in METRICS:
            p = pairs(q[SIGNED],q[ARM],metric,rng)
            if p:
                out.append(dict(zip(keys,key),arm=SIGNED,reference=ARM,metric=metric,**p))
    pd.DataFrame(out).to_csv(OUT/"paired.csv",index=False)


def run(seeds):
    OUT.mkdir(exist_ok=True)
    _,src,fields,held,fixed,identity = source_bank()
    score(pd.concat([fit(seed,src,fields,held,fixed,identity) for seed in seeds],ignore_index=True))
    save(OUT,seeds=seeds,fit={seed:digest(OUT/str(seed)/"receipt.json") for seed in seeds},updates=len(seeds)*STAGES[-1],
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=list(SEEDS))
    setup()
    run(p.parse_args().seeds)
