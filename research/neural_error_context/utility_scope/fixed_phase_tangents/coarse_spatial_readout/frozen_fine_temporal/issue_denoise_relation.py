"""Issue a learned stage-relation correction with cached clean predictions."""

import argparse
from pathlib import Path

import torch

from band_readout import features
from denoise_relation import WIRING, relation_inputs
from fit_dynamic import setup
from issue_boundary import prepare
from matched_training import forecast
from run_band_fit import issue_checkpoint
from run_denoise_relation import load_model
from temporal_state import temporal_features

FIELDS = {"observed","native","history","hidden","rate","clean_stages"}


@torch.inference_mode()
def ready(packet,auxiliary,fine_weight):
    if set(packet)!=FIELDS:
        raise ValueError("Expected legal observed and issued fields plus the four clean stages")
    stage=packet["clean_stages"]
    if stage.shape!=(len(packet["observed"]),4,2,20,8,16) or not torch.isfinite(stage).all():
        raise ValueError("Expected clean fields from all four native stages")
    fields={k:v for k,v in packet.items() if k!="clean_stages"}
    record=prepare(fields,auxiliary)
    view,_,aux=record
    anchor=issue_checkpoint(fine_weight,"fine",features(record))
    base=temporal_features(view,aux,anchor,build_control=False)
    return relation_inputs(base,stage,view)[0]


@torch.inference_mode()
def issue(packet,auxiliary,fine_weight,relation_weight,arm):
    return forecast(load_model(relation_weight),ready(packet,auxiliary,fine_weight),"attention",arm)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm",choices=WIRING)
    parser.add_argument("auxiliary",type=Path)
    parser.add_argument("fine_weight",type=Path)
    parser.add_argument("relation_weight",type=Path)
    parser.add_argument("packet",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    setup()
    torch.set_num_threads(4)
    x=torch.load(args.packet,map_location="cpu",weights_only=True)
    y=issue(x,args.auxiliary,args.fine_weight,args.relation_weight,args.arm)
    torch.save({"forecast":y},args.output)
