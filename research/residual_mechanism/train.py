"""Fit using H,B only in the prediction call; both objectives share all examples."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np
import torch

from research.dy_state.common import dataset
from research.dy_residual.data import digest, normalization, read_json, save_json
from .model import Corrector

HERE=Path(__file__).resolve().parent
OUT=Path(os.environ.get("MECHANISM_OUT",HERE/"results"))
CFG=read_json(HERE/"protocol.json")
DEVICE=os.environ.get("MECHANISM_DEVICE","cuda")


def setup():
    torch.set_num_threads(3)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    OUT.mkdir(exist_ok=True,parents=True)


def model(kind):
    # These are the packaged input statistics used by corr's single_window_residual.
    record=read_json(HERE.parent/"dy_residual/results/cache-fit.json")["native"]
    stats=[torch.tensor(record[k]).view(1,2,1,1,1) for k in ("channel_mean","channel_std")]
    return Corrector(kind,*stats,tile=CFG["tile"],unit=CFG["unit"]).to(device=DEVICE,memory_format=torch.channels_last_3d)


def sync():
    if DEVICE.startswith("cuda"):
        torch.cuda.synchronize()


@torch.no_grad()
def evaluate(net, blocks):
    h,b,y=blocks
    residual=torch.cat([net(a,c) for a,c in zip(h.split(4),b.split(4))])
    return (y-b-residual).double().square().mean((0,2,3,4)).tolist()


def fit(protocol, seed):
    folder=OUT/protocol/str(seed)
    folder.mkdir(exist_ok=True,parents=True)
    (fit,cases),(valid,held)=[dataset(protocol,r) for r in ("fit","selection")]
    assert set(c["file"] for c in held).isdisjoint(c["file"] for c in cases)
    _,scale=normalization(fit[0],fit[2])
    scale=scale.to(DEVICE)
    fit,valid=[tuple(v.to(DEVICE) for v in block) for block in (fit,valid)]
    rng=np.random.default_rng(seed)
    stream=rng.integers(len(cases),size=(CFG["steps"],CFG["batch"]))
    indices=torch.as_tensor(stream,device=DEVICE)
    receipt=dict(seed=seed,protocol=protocol,device=DEVICE,torch=str(torch.__version__),
                 hardware=torch.cuda.get_device_name() if DEVICE=="cuda" else "cpu",
                 train_scale=scale.flatten().tolist(),fit_cases=[(c["file"],c["start"]) for c in cases],
                 selection_cases=[(c["file"],c["start"]) for c in held],
                 stream_sha256=hashlib.sha256(stream.tobytes()).hexdigest(),methods={})
    for kind,objectives in CFG["arms"].items():
        for objective in objectives:
            arm=f"{kind}-{objective}"
            torch.manual_seed(seed)
            net=model(kind)
            opt=torch.optim.AdamW(net.parameters(),lr=CFG["lr"],weight_decay=CFG["weight_decay"])
            sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,CFG["steps"],eta_min=CFG["end_lr"])
            trace=[]
            def record(step):
                train,validation=(evaluate(net,block) for block in (fit,valid))
                trace.append(dict(step=step,fit=train,selection=validation))
                return sum(validation)/2
            record(0)
            best=float("inf")
            seconds=0.
            for j,idx in enumerate(indices,1):
                if j==1 or j-1 in CFG["checkpoints"]:
                    sync()
                    tic=time.perf_counter()
                h,b,y=(x[idx] for x in fit)
                err=net(h,b)-(y-b)
                if objective=="standard":
                    # Overall common loss scale matches physical in the v channel.
                    err=err*(scale.min()/scale)
                loss=(err/CFG["unit"]).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),CFG["grad_clip"])
                opt.step()
                sched.step()
                if j in CFG["checkpoints"]:
                    sync()
                    seconds+=time.perf_counter()-tic
                    mse=record(j)
                    if mse<best:
                        best=mse
                        step=j
                        torch.save(net.state_dict(),folder/f"{arm}.pt")
            torch.save(net.state_dict(),folder/f"{arm}-final.pt")
            receipt["methods"][arm]=dict(selected=step,selection=best,history=trace,
                seconds=seconds,windows=stream.size,steps=len(stream),parameters=sum(p.numel() for p in net.parameters()),
                selected_sha256=digest(folder/f"{arm}.pt"),final_sha256=digest(folder/f"{arm}-final.pt"))
            save_json(folder/"training.json",receipt)
            print(protocol,seed,arm,"selected",step,"mse",best,"training_seconds",round(seconds,2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("protocol",choices=["cross","same"])
    p.add_argument("seed",type=int,choices=CFG["seeds"])
    args=p.parse_args()
    setup()
    fit(args.protocol,args.seed)
