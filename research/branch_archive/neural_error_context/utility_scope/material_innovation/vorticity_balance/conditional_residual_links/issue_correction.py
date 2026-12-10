"""Apply the fitted link corrector to legal features from one issued forecast."""

from joint_data import Window
from joint_corrector import ARMS, LinkCorrector, features, predict

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

FIELDS = ("anchor","query","clean","support_key","support_error","support_motion")


def prepare(package):
    # All values are produced by the frozen forecast packet and the observed-only auxiliary.
    return features(Window(package,package.clean,None,None,None))


def loaded(checkpoint,pack):
    size = pack.frame.shape[-1],pack.shared.shape[-1]+pack.edge["aligned"].shape[-1]
    model = LinkCorrector(*size).to(pack.anchor.device).eval()
    model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
    return model


def issue(source,checkpoint,output,arm,device):
    with np.load(source,allow_pickle=False) as data:
        fields = {k:torch.as_tensor(data[k],dtype=torch.float32,device=device) for k in FIELDS}
    unknown = [name for name,t in fields.items() if not torch.isfinite(t).all()]
    if unknown:
        raise ValueError(f"Nonfinite fields in the issue packet: {', '.join(unknown)}")
    packet = SimpleNamespace(**fields)
    if packet.anchor.ndim!=5 or packet.anchor.shape[1:]!=(2,20,32,64):
        raise ValueError("Expected an N × 2 × 20 × 32 × 64 strong point forecast.")
    known = prepare(packet)
    prediction = predict(loaded(checkpoint,known),known,arm)
    with Path(output).open("wb") as stream:
        np.save(stream,prediction.cpu().numpy(),allow_pickle=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet",type=Path)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--arm",choices=ARMS,default=ARMS[0])
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    issue(args.packet,args.checkpoint,args.output,args.arm,args.device)
