"""Issue a temporal correction from one already issued Native velocity forecast."""

import argparse
from pathlib import Path

import torch

from band_readout import features
from fit_dynamic import setup
from issue_boundary import prepare
from matched_training import forecast
from run_band_fit import issue_checkpoint
from run_temporal import fitted_model
from temporal_state import ARMS, temporal_features


@torch.inference_mode()
def prepare_forecast(inputs, auxiliary, fine_weight):
    # prepare validates exact packet keys and rejects any truth field.
    legal = prepare(inputs, auxiliary)
    original,_,short = legal
    anchor=issue_checkpoint(fine_weight,"fine",features(legal))
    return temporal_features(original,short,anchor)


@torch.inference_mode()
def issue(inputs, auxiliary, fine_weight, temporal_weight, arm):
    condition=prepare_forecast(inputs,auxiliary,fine_weight)
    mode,key=ARMS[arm]
    return forecast(fitted_model(temporal_weight),condition,mode,key)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm",choices=ARMS)
    cli.add_argument("auxiliary",type=Path)
    cli.add_argument("fine_weight",type=Path)
    cli.add_argument("temporal_weight",type=Path)
    cli.add_argument("packet",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    setup()
    torch.set_num_threads(4)
    packet=torch.load(args.packet,map_location="cpu",weights_only=True)
    prediction=issue(packet,args.auxiliary,args.fine_weight,args.temporal_weight,args.arm)
    torch.save({"forecast":prediction},args.output)
