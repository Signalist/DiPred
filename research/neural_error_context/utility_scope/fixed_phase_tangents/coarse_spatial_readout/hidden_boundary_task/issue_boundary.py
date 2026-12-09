"""Issue fitted bounded-scope correctors from a frozen legal measurement packet."""

import argparse
from pathlib import Path

import torch

from boundary_data import design
from fit_dynamic import setup
from fit_phase import trusted
from fresh_state import CUTS
from generator import load
from hidden_context import BoundaryReadout, ROUTES
from hidden_resolution import RESOLUTION, ResolutionReadout, detailed
from matched_training import forecast


SCHEMES={"context":(BoundaryReadout,ROUTES,design),"resolution":(ResolutionReadout,RESOLUTION,detailed)}
KEYS={"observed","native","history","hidden","rate"}


@torch.inference_mode()
def prepare(inputs,auxiliary):
    if set(inputs)!=KEYS:
        raise ValueError("Expected only observed, native, history, hidden, and rate")
    x=inputs["observed"]
    if x.ndim!=5 or x.shape[1:]!=(2,20,32,64) or len(x)==0:
        raise ValueError("Expected nonempty B×2×20×32×64 past")
    for name in ("observed","native","history","hidden"):
        z=inputs[name]
        if z.dtype!=torch.float32 or z.shape!=x.shape or not torch.isfinite(z).all():
            raise ValueError(f"Unexpected tensor at {name}")
    rate=inputs["rate"].cpu()
    if rate.shape!=(len(x),) or not torch.isin(rate,rate.new_tensor([1,2])).all():
        raise ValueError("Invalid cadence")
    head=load(auxiliary,"latest")
    long=[];verify=[]
    for x0,dt in zip(x.cuda().split(12),(.02*rate.cuda().float()).split(12)):
        long.append(head(x0,dt,20).cpu())
        verify.append(torch.stack([head(x0[:,:,:c],dt,4).cpu() for c in CUTS],1))
    fields=dict(x=x,b=inputs["native"],h=inputs["history"],hidden=inputs["hidden"],
                rows=[dict(rate=int(v)) for v in rate.tolist()])
    return fields,None,dict(whole=torch.cat(long),short=torch.cat(verify))


@torch.inference_mode()
def read(weights,ready,scheme,arm):
    trusted(weights.parent,weights.name)
    cls,modes,_=SCHEMES[scheme]
    model=cls().cuda().eval()
    model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    route,key=modes[arm]
    return forecast(model,ready,route,key)


def run():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scheme",choices=SCHEMES)
    cli.add_argument("auxiliary",type=Path)
    cli.add_argument("weight",type=Path)
    cli.add_argument("packet",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--arm",required=True)
    options=cli.parse_args()
    setup()
    torch.set_num_threads(4)
    _,_,features=SCHEMES[options.scheme]
    data=torch.load(options.packet,map_location="cpu",weights_only=True)
    ready=features(prepare(data,options.auxiliary))
    v=read(options.weight,ready,options.scheme,options.arm)
    torch.save({"forecast":v},options.output)


if __name__=="__main__":
    run()
