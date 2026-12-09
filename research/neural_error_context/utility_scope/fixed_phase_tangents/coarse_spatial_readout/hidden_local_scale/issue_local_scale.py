"""Apply a previously fitted local-scale forecast corrector on a legal input packet."""

import argparse
from pathlib import Path

import torch

from fit_dynamic import setup
from fit_phase import trusted
from issue_boundary import prepare
from matched_training import forecast
from run_local_scale import LocalScaleReadout,MODES,features,model_key


@torch.inference_mode()
def issue(weights,prepared,mode):
    trusted(weights.parent,weights.name)
    net=LocalScaleReadout().cuda().eval()
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    return forecast(net,prepared,mode,model_key(mode))


def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("auxiliary",type=Path)
    p.add_argument("weight",type=Path)
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--mode",choices=MODES,required=True)
    args=p.parse_args()
    setup()
    torch.set_num_threads(4)
    source=torch.load(args.input,map_location="cpu",weights_only=True)
    primary=trusted(args.weight.parent.parent,"draws.csv")
    prepared=features(prepare(source,args.auxiliary),primary["normal"])
    prediction=issue(args.weight,prepared,args.mode)
    torch.save({"forecast":prediction},args.output)


if __name__=="__main__":
    run()
