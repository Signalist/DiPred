"""Preregistered regularization sweep and shared-parameter spatiotemporal factorial."""
import argparse
from dataclasses import asdict
import json

import torch

from .cl_campaign import calibration_scores
from .cl_evaluate import evaluate
from .cl_model import Arm
from .cl_source import CACHE, SEEDS, save_atomic
from .cl_train import RESULTS, name, train

OUT = CACHE/"spacetime"
LOCK = OUT/"protocol.json"
WEIGHTS = (.005,.5,5.,50.)
NOCL = Arm("no-cl",weight=0)
CL_ARMS = tuple(Arm("spacetime",variant=v) for v in ("temporal","spatial","joint"))
COARSE = tuple(Arm("spacetime",variant=v,weight=w) for w in (.005,.05,.5)
               for v in ("temporal","spatial","joint"))
SWEEP = tuple(Arm("gram",weight=w) for w in WEIGHTS)


def preregister():
    receipt = dict(seeds=SEEDS,requested_lambda=WEIGHTS,
                   arms=[asdict(a) for a in (NOCL,*SWEEP,*CL_ARMS)], optimizer_steps=120,
                   coarse=[asdict(a) for a in (NOCL,*COARSE)],coarse_updates=50,
                   score_split=["calibration","test","cylinder"],task="B",
                   horizon=180,primary_metrics=["physical_mse","dynamic_mse"],
                   spatial_domain={"dx_cells":[-6,6],"dy_cells":[-2,2]},
                   primary_selection="Factorial weight .05 fixed before scores; other weights are source-only coarse tuning.",
                   training="identical frozen SimpleRes foundation and identical self-generated rolling histories by protocol, same frame head architecture across arms, no window-age input")
    OUT.mkdir(parents=True,exist_ok=True)
    content=json.dumps(receipt,indent=2)+"\n"
    if LOCK.exists():
        assert content==LOCK.read_text()
    else:
        LOCK.write_text(content)


def source(seed,role):
    return torch.load(CACHE/f"shared-{role}-B-{seed}.pt",map_location="cpu")


def coarse():
    preregister()
    for seed in SEEDS:
        fit,val=(source(seed,role) for role in ("fit","calibration"))
        for arm in (NOCL,*COARSE):
            ck=train(arm,seed,"st-coarse",50,fit)
            score=OUT/(ck.stem+"-cal.pt")
            if not score.exists():
                save_atomic(calibration_scores(ck,val),score)


def fit_and_evaluate(arms):
    preregister()
    for seed in SEEDS:
        fit=source(seed,"fit")
        for arm in (NOCL,*arms):
            ck=train(arm,seed,"closed",120,fit)
            for role in ("calibration","test","cylinder"):
                evaluate(ck,role,"B",label_lock=LOCK)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--phase",choices=("coarse","factorial","lambda","score-lambda","extrapolate"),required=True)
    args=p.parse_args()
    if args.phase=="coarse":
        coarse()
    elif args.phase=="lambda":
        fit_and_evaluate(SWEEP)
    elif args.phase=="score-lambda":
        preregister()
        for seed in SEEDS:
            for arm in (NOCL,*SWEEP):
                checkpoint=RESULTS/(name(arm,seed,"closed","fit")+".pt")
                if not checkpoint.exists():
                    raise FileNotFoundError(checkpoint)
                for role in ("calibration","test","cylinder"):
                    evaluate(checkpoint,role,"B",label_lock=LOCK)
    elif args.phase=="extrapolate":
        preregister()
        for seed in SEEDS:
            for arm in (NOCL,*CL_ARMS):
                cp=RESULTS/(name(arm,seed,"closed","fit")+".pt")
                a=evaluate(cp,"test","B",label_lock=LOCK)
                b=evaluate(cp,"test","B",label_lock=LOCK,leads=360)
                short,long=[torch.load(p,map_location="cpu")["results"] for p in (a,b)]
                for s,l in zip(short,long):
                    assert s["meta"]==l["meta"]
                    assert all(torch.equal(s["frame"][i]["physical_mse"],l["frame"][i]["physical_mse"]) for i in range(9))
    else:
        fit_and_evaluate(CL_ARMS)
