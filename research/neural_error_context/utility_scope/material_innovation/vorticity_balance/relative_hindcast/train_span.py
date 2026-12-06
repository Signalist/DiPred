"""Refit a signed vector head outside the per-frame line of two forecast endpoints."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fit_material import set_device
from fit_cylinder_state import schedule
from kinematics_data import digest
import run_hindcast as runner
from motion_controls import SEEDS
from sequence_model import low,synthesize

OUT=runner.HERE/"span_runs"
ARMS=("signed","absolute","mispaired","observed","direct")
PROTOCOL=runner.HERE/"SPAN_PROTOCOL.md"


class SpanHead(runner.ResidualHead):
    def forward(self,current,backtest,base,difference,arm):
        point,state=super().forward(current,backtest,base,difference,arm)
        delta=point-base
        axis=(1,3,4)
        direction=synthesize(low(difference))
        norm=direction.square().sum(axis,keepdim=True)
        scale=(delta*direction).sum(axis,keepdim=True)/norm.clamp_min(1e-12)
        return base+delta-scale*direction,state


def freeze_blended_point(p,coefficients):
    coefficient=p.base.new_tensor([coefficients[int(r)] for r in p.idx.rate])[:,None,:,None,None]
    remainder=p.history-p.base
    p.base=p.base+coefficient*remainder
    p.history=remainder


def main(seed):
    set_device()
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=True
    root=OUT/str(seed)
    root.mkdir(exist_ok=True,parents=True)
    previous=runner.OUT/str(seed)
    old=runner.read_json(previous/"lock.json")
    done=runner.read_json(previous/"receipt.json")
    assert done["freeze"]==digest(previous/"lock.json")
    panels=[runner.Panel(k,seed) for k in runner.PANELS]
    fit=panels[0]
    weights=runner.fit_controls(fit)
    assert json.loads(json.dumps(weights))==old["coefficients"]
    for d in panels:
        freeze_blended_point(d,weights)
    d=fit.idx
    order=schedule(d,seed,runner.STEPS[-1])
    denom=fit.base.new_tensor(d.rate.map({int(r):v for r,v in old["scales"].items()}).to_numpy())
    draws=root/"draws.csv"
    pd.DataFrame([dict(update=k+1,file=d.file.iloc[i],position=int(i),rate=d.rate.iloc[i])
                  for k,b in enumerate(order) for i in b]).to_csv(draws,index=False)
    assert digest(draws)==old["draws"]
    proof=dict(code=digest(Path(__file__)),protocol=digest(PROTOCOL),original=digest(previous/"receipt.json"),
               draws=digest(draws),fixed_coefficients=weights,new_native_denoises=0,
               independent_confirmation_opened=0)
    lock=root/"lock.json"
    if lock.exists():
        assert runner.read_json(lock)==json.loads(json.dumps(proof))
    else:
        runner.write(lock,proof)
    runner.ResidualHead=SpanHead
    trained={a:runner.train(a,seed,panels,order,denom,root) for a in ARMS}
    assert len({v["parameters"] for v in trained.values()})==1
    errors={}
    d=panels[1:]
    for a in ARMS:
        m=SpanHead().cuda().eval()
        path=root/a/"step600.pt"
        assert digest(path)==trained[a]["products"][path.name]
        m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        errors[a]={}
        for p in d:
            value=runner.evaluate(m,a,p)
            diff=(value-p.base).double()
            q=p.history.double()
            inner=(diff*q).sum((1,3,4)).abs()
            scale=diff.square().sum((1,3,4)).sqrt()*q.square().sum((1,3,4)).sqrt()
            err=(inner/scale.clamp_min(1e-12)).max().item()
            assert err<1e-3,err
            errors[a][p.name]=err
    runner.write(root/"receipt.json",dict(freeze=digest(lock),seed=seed,arms={k:digest(root/k/"receipt.json") for k in ARMS},
          maximum_normalized_parallel_alignment=errors,new_native_denoises=0,independent_confirmation_opened=0))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=SEEDS,default=42)
    main(p.parse_args().seed)
