"""Issue a fitted two-band temporal correction from a legal cached forecast."""

import argparse
from pathlib import Path

import torch

from coarse_temporal import ARMS
from fit_dynamic import setup
from issue_temporal import prepare_forecast
from matched_training import forecast
from run_coarse_temporal import load


@torch.inference_mode()
def issue(packet, auxiliary, anchor_weight, corrector_weight, arm):
    design=prepare_forecast(packet,auxiliary,anchor_weight)
    return forecast(load(corrector_weight),design,arm,"aligned")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm",choices=ARMS)
    parser.add_argument("auxiliary",type=Path)
    parser.add_argument("anchor_weight",type=Path)
    parser.add_argument("corrector_weight",type=Path)
    parser.add_argument("packet",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    setup()
    torch.set_num_threads(4)
    packet=torch.load(args.packet,map_location="cpu",weights_only=True)
    q=issue(packet,args.auxiliary,args.anchor_weight,args.corrector_weight,args.arm)
    torch.save({"forecast":q},args.output)
