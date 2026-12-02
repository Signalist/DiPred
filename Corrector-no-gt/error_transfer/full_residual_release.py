"""Audit deployment dependencies and each actual denoiser input on a selected learned model."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from flow import CHECKPOINT,fields,records,sha
from .data import ROOT
from .full_residual import Forecast,weights


@torch.inference_mode()
def audit(width,interaction,variant):
    row=dict(records("development")[0],start=0)
    x=fields([row],0,20)
    original_load=torch.load
    seen=[]
    def load(path,*args,**kwargs):
        seen.append(Path(path).resolve())
        return original_load(path,*args,**kwargs)
    with patch.object(torch,"load",load):
        m=Forecast(width,interaction,"direct",42,variant)
        expected=x
        labels=[]
        count=0
        def ran(module,args):
            labels.extend(args[1].cpu().tolist())
            actual=(expected-m.base.mean)/m.base.std
            assert torch.equal(actual,args[2])
        def issued(t,h,b,v):
            nonlocal expected,count
            assert t==count*20 and torch.equal(h,expected)
            expected=v
            count+=1
        hook=m.base.net.net.register_forward_pre_hook(ran)
        try:
            v=m(x,200,observe=issued)
        finally:
            hook.remove()
    assert seen==[CHECKPOINT.resolve(),weights(width,interaction,"direct",42,variant).resolve()]
    assert labels==[99,66,33,0]*10 and count==10 and v.shape==(1,2,200,32,64)
    out=dict(forecast_horizon=200,physical_frame_seconds=.02,input_shape=list(x.shape),forecast_shape=list(v.shape),
             self_feedback_windows=count,checked_denoiser_inputs=len(labels),labels_per_window=labels[:4],
             loaded_files=[dict(file=p.name,bytes=p.stat().st_size,sha256=sha(p)) for p in seen])
    filename="full_residual_release"+("_"+variant if variant else "")+".json"
    (ROOT/"results"/filename).write_text(json.dumps(out,indent=2)+"\n")
    print(out,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--width",type=int,default=64)
    p.add_argument("--interaction",choices=("independent","temporal"),default="independent")
    p.add_argument("--variant",default="")
    args=p.parse_args()
    audit(args.width,args.interaction,args.variant)
