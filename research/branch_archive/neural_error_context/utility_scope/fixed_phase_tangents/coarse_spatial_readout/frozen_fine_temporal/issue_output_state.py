"""Issue a learned signed-state forecast from an observed-only prepared packet."""

import argparse
from pathlib import Path

import torch

from fit_dynamic import setup
from issue_temporal import prepare_forecast
from matched_training import forecast
from output_state import MODES
from run_output_state import model


@torch.inference_mode()
def issue(packet, auxiliary, fine_weight, state_weight, arm):
    ready=prepare_forecast(packet,auxiliary,fine_weight)
    return forecast(model(state_weight),ready,arm,"aligned")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm",choices=MODES)
    cli.add_argument("auxiliary",type=Path)
    cli.add_argument("fine_weight",type=Path)
    cli.add_argument("state_weight",type=Path)
    cli.add_argument("packet",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    setup()
    torch.set_num_threads(4)
    x=torch.load(args.packet,map_location="cpu",weights_only=True)
    field=issue(x,args.auxiliary,args.fine_weight,args.state_weight,args.arm)
    torch.save({"forecast":field},args.output)
