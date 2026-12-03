"""Issue forecasts from exactly 20 measured frames; return physical velocities."""
import argparse
from pathlib import Path
import torch
from .model import Corrector
from .frame import FrameCorrector
from .geometry import feature,field
from research.structured_residual.core import Native


@torch.inference_mode()
def predict(history,native,head=None,horizon=20,stride=20,feedback=True):
    if history.ndim!=5 or history.shape[1:]!=(2,20,32,64):
        raise ValueError("history must have shape [batch,2,20,32,64]")
    if stride not in (1,20) or horizon<=0 or horizon%stride:
        raise ValueError("horizon must be a positive multiple of the stride (1 or 20)")
    ctx=history
    issued=[]
    for _ in range(horizon//stride):
        window=native(ctx)
        if stride==1:
            raw=window[:,:,0]
            z=raw if head is None else raw+head(raw)
            issued.append(z.unsqueeze(2))
            ctx=torch.cat((ctx[:,:,1:],(z if feedback else raw).unsqueeze(2)),dim=2)
        else:
            if isinstance(head,torch.Tensor):
                features,_=feature(ctx.double(),window.double())
                change=field(features[...,:len(head)]@head,window.double()).to(window)
            else:
                change=0 if head is None else head(ctx,window)
            z=window+change
            issued.append(z)
            ctx=z if feedback else window
    return torch.cat(issued,dim=2)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--kind",choices=["Native","SimpleRes","Wide","Tangent","Shifted","Motion","LeadOnly","FrameDirect","FrameTangent"],default="Native")
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--device",default="cuda")
    p.add_argument("--open",action="store_true")
    p.add_argument("--horizon",type=int,choices=[20,200],default=20)
    p.add_argument("--stride",type=int,choices=[1,20],default=20)
    a=p.parse_args()
    if a.kind!="Native" and ((a.stride==1)!=a.kind.startswith("Frame") or a.checkpoint is None):
        p.error("select a checkpoint and a model compatible with the requested stride")
    native=Native(device=a.device)
    head=None
    if a.kind!="Native":
        saved=torch.load(a.checkpoint,map_location=a.device)
        if a.kind in ("Motion","LeadOnly"):
            head=saved
        else:
            cls=FrameCorrector if a.stride==1 else Corrector
            head=cls(a.kind,native.mean,native.std).to(a.device)
            head.load_state_dict(saved)
            head.eval()
    h=torch.load(a.input,map_location=a.device)
    torch.save(predict(h,native,head,a.horizon,a.stride,not a.open).cpu(),a.output)
