"""Apply a fitted generator-conditioned head to one already-issued Native trajectory."""

import argparse
from pathlib import Path

import torch

from fit_dynamic import setup
from fit_phase import trusted
from generator import MODES, issue, load
from generator_corrector import ANCHORS, ARMS, SupportResidual, features, issue_head, observed_context


FIELDS=("observed","native","history","strong","rate","dt")


@torch.inference_mode()
def conditions(outer_weights, fields, device):
    if set(fields)!=set(FIELDS):
        raise ValueError(f"Expected only {', '.join(FIELDS)}")
    x=fields["observed"]
    if x.ndim!=5 or x.shape[1:]!=(2,20,32,64) or len(x)==0:
        raise ValueError("Expected nonempty B×2×20×32×64 observation")
    for key in FIELDS[:4]:
        value=fields[key]
        if value.shape!=x.shape or value.dtype!=torch.float32 or not torch.isfinite(value).all():
            raise ValueError(f"Incorrect layout or value in {key}")
    rate,dt=fields["rate"],fields["dt"]
    if rate.shape!=(len(x),) or dt.shape!=rate.shape or not torch.isin(rate,rate.new_tensor([1,2])).all():
        raise ValueError("Expected an actual cadence for all windows")
    torch.testing.assert_close(dt,rate.to(dt.dtype)*.02,atol=1e-7,rtol=0)
    x,b,h,v=(fields[k].to(device) for k in FIELDS[:4])
    rate=rate.to(device)
    actual=dt.to(device,dtype=x.dtype)
    results={kind:issue(load(outer_weights/kind,kind,device),x,actual) for kind in MODES}
    auxiliary={k: pair[0] for k,pair in results.items()}
    supports={k:pair[1] for k,pair in results.items()}
    information=(x,b,h,rate,auxiliary,observed_context(x,supports))
    return information,{**auxiliary,"strong":v}


@torch.inference_mode()
def read(net_weights, arm, reference, information, anchors, device):
    trusted(net_weights.parent,net_weights.name)
    model=SupportResidual().to(device).eval()
    model.load_state_dict(torch.load(net_weights,map_location="cpu",weights_only=True))
    x,b,h,rate,aux,ctx=information
    return issue_head(model,features(x,b,h,anchors[reference],rate,aux,ctx),arm)


def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("outer_auxiliary_weights",type=Path)
    p.add_argument("head_weights",type=Path)
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--reference",choices=ANCHORS,required=True)
    p.add_argument("--device",default="cpu")
    options=p.parse_args()
    setup()
    torch.set_num_threads(4)
    packet=torch.load(options.input,map_location="cpu",weights_only=True)
    data,anchors=conditions(options.outer_auxiliary_weights,packet,options.device)
    point=read(options.head_weights,options.arm,options.reference,data,anchors,options.device)
    torch.save({"forecast":point},options.output)


if __name__=="__main__":
    run()
