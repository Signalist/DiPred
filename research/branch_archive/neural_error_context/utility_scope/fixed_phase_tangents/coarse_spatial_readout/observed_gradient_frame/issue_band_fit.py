"""Independent band-corrector inference from a frozen lawful packet."""

import argparse
from pathlib import Path

import torch

from band_readout import ARMS, BandReadout, features
from fit_dynamic import setup
from fit_phase import trusted
from issue_boundary import prepare
from matched_training import forecast


def load(weights):
    trusted(weights.parent, weights.name)
    model = BandReadout().cuda().eval()
    model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    return model


@torch.inference_mode()
def issue(inputs, auxiliary, model, arm):
    mode, key = ARMS[arm]
    return forecast(model,features(prepare(inputs,auxiliary)),mode,key)


def run():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm",choices=ARMS)
    cli.add_argument("auxiliary",type=Path)
    cli.add_argument("weight",type=Path)
    cli.add_argument("packet",type=Path)
    cli.add_argument("output",type=Path)
    args = cli.parse_args()
    setup()
    torch.set_num_threads(4)
    packet = torch.load(args.packet,map_location="cpu",weights_only=True)
    result = issue(packet,args.auxiliary,load(args.weight),args.arm)
    torch.save({"forecast":result},args.output)


if __name__ == "__main__":
    run()
