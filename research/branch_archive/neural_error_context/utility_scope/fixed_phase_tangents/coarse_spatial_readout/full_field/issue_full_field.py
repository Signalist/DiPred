"""Run the field corrector from already issued, target-free forecast tensors."""

import argparse
from pathlib import Path

import torch

from differential_data import Support
from fit_dynamic import setup
from stage_refinement_fields import filestamp

from field_data import target_free
from spatial_model import ARMS, SpatialCorrector
from train_full_field import readout


@torch.no_grad()
def issue(packet,weights,arm):
    pure=ARMS[arm][-1]
    expected={"observed","rate","history","history_center"} if pure else {"observed","rate","history","native","anchor"}
    assert set(packet)==expected
    x,rate,h=(packet[k].cuda() for k in ("observed","rate","history"))
    if pure:
        hc=packet["history_center"].cuda()
        n,z=torch.zeros_like(x),torch.zeros_like(x)
    else:
        n,z=packet["native"].cuda(),packet["anchor"].cuda()
        hc=h
    q=target_free(x,n,h,z,hc,rate,Support())
    recipe=SpatialCorrector().cuda()
    recipe.load_state_dict(weights)
    y,d,_=readout(recipe,q,arm,slice(None))
    return y.cpu(),d.cpu()


def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet",type=Path)
    p.add_argument("weights",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--arm",choices=tuple(ARMS),default="signed_recurrent")
    p.add_argument("--input-sha")
    x=p.parse_args()
    setup()
    torch.set_num_threads(4)
    if x.input_sha:
        assert filestamp(x.packet)==x.input_sha
    packet=torch.load(x.packet,map_location="cpu",weights_only=True)
    w=torch.load(x.weights,map_location="cpu",weights_only=True)
    v,d=issue(packet,w,x.arm)
    torch.save(dict(point=v,correction=d,weights=filestamp(x.weights),issued_fields=filestamp(x.packet),
                    extra_native_denoises=0),x.output)


if __name__=="__main__":
    run()
