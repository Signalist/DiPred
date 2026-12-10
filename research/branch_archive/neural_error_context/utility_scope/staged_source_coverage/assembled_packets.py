"""Keep the exact issued source and evaluation features identical across refits."""

import json

import pandas as pd
import torch

from continuous_head import ContinuousPacket
from fit_phase import trusted
from phase_regime_data import Inputs
from state_head import Packet

NAME = "assembled.pt"


def export(p):
    f=p.features
    q=f.phase
    return dict(x=f.x.cpu(),shared=q.shared.cpu(),scale=q.scale.cpu(),difference=f.difference.cpu(),
                phase={k:v.cpu() for k,v in q.phase.items()},support={k:v.cpu() for k,v in q.support.items()},
                anchor=p.anchor.cpu(),raw_difference=p.raw_difference.cpu())


def restore(v):
    phase=Inputs(v["shared"].cuda(),{k:a.cuda() for k,a in v["phase"].items()},
                 {k:a.cuda() for k,a in v["support"].items()},v["scale"].cuda(),None)
    features=Packet(v["x"].cuda(),None,None,phase,v["difference"].cuda())
    return ContinuousPacket(features,v["anchor"].cuda(),None,None,v["raw_difference"].cuda())


def store_common(folder,common):
    p,y,w,draw,held,opened,identity=common

    def eval_packet(items):
        return [(r.to_json(orient="records",double_precision=15),{"y":b["y"].cpu()},export(q)) for r,b,q in items]

    path=folder/NAME
    torch.save(dict(source=export(p),y=y.cpu(),w=w.cpu(),draw={k:torch.from_numpy(v) for k,v in draw.items()},
                    held=eval_packet(held),opened=eval_packet(opened),identity=identity),path)


def load_common(folder):
    trusted(folder,NAME)
    b=torch.load(folder/NAME,map_location="cpu",weights_only=True)

    def eval_packet(items):
        return [(pd.DataFrame(json.loads(r)),bank,restore(q)) for r,bank,q in items]

    draw={k:v.numpy() for k,v in b["draw"].items()}
    return (restore(b["source"]),b["y"].cuda(),b["w"].cuda(),draw,
            eval_packet(b["held"]),eval_packet(b["opened"]),b["identity"])
