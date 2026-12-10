"""Apply a strong-reference residual state to an already-issued legal twenty-frame packet."""

import argparse
from pathlib import Path

import torch

from fit_dynamic import setup
from fit_phase import trusted
from fresh_state import ARMS, CUTS, FreshResidual, lawful_features
from generator import load


FIELDS=("observed","native","history","hidden","rate")


@torch.inference_mode()
def prepare(auxiliary_weights, inputs):
    if set(inputs)!=set(FIELDS):
        raise ValueError(f"Expected only {', '.join(FIELDS)}")
    x=inputs["observed"]
    if x.ndim!=5 or x.shape[1:]!=(2,20,32,64) or len(x)==0:
        raise ValueError("Expected B×2×20×32×64 observation")
    for name in FIELDS[:4]:
        value=inputs[name]
        if value.shape!=x.shape or value.dtype!=torch.float32 or not torch.isfinite(value).all():
            raise ValueError(f"Invalid {name}")
    rates=inputs["rate"].detach().cpu()
    if rates.shape!=(len(x),) or not torch.isin(rates,rates.new_tensor([1,2])).all():
        raise ValueError("Cadence must be provided for each window")
    model=load(auxiliary_weights,"latest")
    actual=rates.cuda().float()*.02
    full,short=[],[]
    for x0,dt in zip(x.cuda().split(12),actual.split(12)):
        full.append(model(x0,dt,20))
        short.append(torch.stack([model(x0[:,:,:t],dt,4) for t in CUTS],1))
    support={"whole":torch.cat(full),"short":torch.cat(short)}
    fields=dict(x=x,b=inputs["native"],h=inputs["history"],hidden=inputs["hidden"],
                rows=[{"rate":float(v)} for v in rates.tolist()])
    return lawful_features(fields,support)


@torch.inference_mode()
def issue(weights, prepared, arm):
    trusted(weights.parent,weights.name)
    model=FreshResidual().cuda().eval()
    model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    query,anchor,scale=prepared
    mode,carry=ARMS[arm]
    result=[model(q,a,s,carry)[0].cpu() for q,a,s in zip(query[mode].split(12),anchor.split(12),scale.split(12))]
    return torch.cat(result)


def run():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("auxiliary_weights",type=Path)
    cli.add_argument("head_weights",type=Path)
    cli.add_argument("input",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--arm",choices=ARMS,required=True)
    options=cli.parse_args()
    setup()
    torch.set_num_threads(4)
    tensors=torch.load(options.input,map_location="cpu",weights_only=True)
    forecast=issue(options.head_weights,prepare(options.auxiliary_weights,tensors),options.arm)
    torch.save({"forecast":forecast},options.output)


if __name__=="__main__":
    run()
