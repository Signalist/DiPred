"""Issue the local-direction probe from only registered observed and forecast tensors."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch

from differential_data import Support
from fit_dynamic import setup
from directional_probe import ARMS, DirectionalProbe, issue, lawful_features


@torch.inference_mode()
def predict(model, arm, fields, helper):
    allowed = {"observed", "native", "history", "anchor", "rate"}
    if set(fields) != allowed:
        raise ValueError("Expected observed, native, history, anchor and rate")
    x = fields["observed"]
    if x.ndim != 5 or x.shape[1:] != (2,20,32,64) or len(x) == 0:
        raise ValueError("Expected B×2×20×32×64 input")
    if any(fields[k].shape != x.shape or not torch.isfinite(fields[k]).all() for k in allowed-{"rate"}):
        raise ValueError("Each input field must be finite and have the observed field shape")
    rate = fields["rate"].detach().cpu()
    if rate.shape != (len(x),) or not torch.isin(rate,rate.new_tensor([1,2])).all():
        raise ValueError("Expected a legal cadence index for each sample")
    case = SimpleNamespace(obs=x,native=fields["native"],history=fields["history"],anchor=fields["anchor"],
                           meta=pd.DataFrame({"rate":rate.numpy()}))
    return issue(model,lawful_features(case,helper),arm)


def load(weights):
    model = DirectionalProbe().cuda().eval()
    model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    return model


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--arm",choices=ARMS,required=True)
    args=p.parse_args()
    setup()
    torch.set_num_threads(4)
    fields=torch.load(args.input,map_location="cpu",weights_only=True)
    forecast=predict(load(args.checkpoint),args.arm,fields,Support())
    torch.save({"forecast":forecast},args.output)


if __name__=="__main__":
    main()
