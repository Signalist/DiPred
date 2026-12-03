"""Predict from 20 measured physical frames with a released, validation-selected CNN."""
import argparse
import json
import torch
from research.residual_20to20.data import digest
from research.structured_residual.core import Native
from .data import OUT
from .evaluate import load_fit
from .model import delta


@torch.no_grad()
def forecast(h, seed=42, family="extended"):
    if not isinstance(h,torch.Tensor) or h.ndim!=5 or h.shape[1:]!=(2,20,32,64):
        raise ValueError("Expected a physical [batch,2,20,32,64] history")
    if not torch.isfinite(h).all():
        raise ValueError("Non-finite observed velocities")
    name="lock.json" if family=="primary" else "extended-lock.json"
    if family not in ("primary","extended"):
        raise ValueError(family)
    lock=json.loads((OUT/name).read_text())
    arm=lock["winner"] if family=="primary" else "extended-"+lock["design"]
    path=OUT/f"{arm}-{seed}.pt"
    if digest(path)!=lock["weights"][str(seed)]:
        raise ValueError("Incorrect checkpoint")
    native=Native()
    model,kind,mu,sd=load_fit(path)
    h=h.to(device="cuda",dtype=torch.float32)
    blocks=[]
    for x in h.split(12):
        b=native(x.contiguous())
        d=delta(model,kind,x,b,mu,sd)
        blocks.append(torch.stack([b,d,b+d]))
    return dict(zip(("base","correction","forecast"),torch.cat(blocks,1).unbind()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observed")
    parser.add_argument("output")
    parser.add_argument("--seed",type=int,default=42,choices=(42,7,109))
    parser.add_argument("--family",choices=("primary","extended"),default="extended")
    args=parser.parse_args()
    result=forecast(torch.load(args.observed,map_location="cpu"),args.seed,args.family)
    torch.save({k:v.cpu() for k,v in result.items()},args.output)
