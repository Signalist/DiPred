"""Estimate a full residual from consecutive physical windows on cached autonomous histories."""
import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from flow import CHECKPOINT, sha
from .data import ROOT
from .full_residual_train import atomic_save
from .parent_error_state import BATCH, SEEDS, STEPS, Trajectories, mean_sq, oscillation, schedule

TAG = "boundary_time_corrector"
ARMS = ("ordered", "reversed_parent", "same_lead")
R = ROOT / "results"


class TimeBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.temporal = nn.Conv3d(width, width, (3, 1, 1), dilation=(dilation, 1, 1),
                                  padding=(dilation, 0, 0), groups=width)
        self.spatial = nn.Conv3d(width, width, (1, 3, 3), padding=(0, 1, 1))
        self.activation = nn.SiLU()

    def forward(self, x):
        return x+self.spatial(self.activation(self.temporal(x)))


class BoundaryCorrector(nn.Module):
    def __init__(self, width, arm):
        super().__init__()
        self.arm = arm
        self.stem = nn.Conv3d(6, width, 3, padding=1)
        self.blocks = nn.Sequential(*(TimeBlock(width,d) for d in (1,2,4,8,12)), nn.SiLU())
        self.readout = nn.Conv3d(width, 2, 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, x):
        raw_parent, correction_parent, raw, _ = x.chunk(4, dim=1)
        # Each arm receives the same fields. The ordering of their channels or time slots
        # governs which physical times are close to each other in the temporal convolutions.
        if self.arm=="same_lead":
            features = torch.cat((raw_parent, correction_parent, raw), dim=1)
        else:
            if self.arm=="reversed_parent":
                raw_parent, correction_parent = [v.flip(2) for v in (raw_parent,correction_parent)]
            issued_features = torch.cat((raw_parent, correction_parent),dim=1)
            prior = torch.cat((issued_features, torch.zeros_like(raw)),dim=1)
            current = torch.cat((torch.zeros_like(issued_features), raw),dim=1)
            features = torch.cat((prior,current),dim=2)
        encoded = self.stem(features.contiguous(memory_format=torch.channels_last_3d))
        return self.readout(self.blocks(encoded))[:, :, -20:]


def checkpoint_paths(arm, seed, width):
    stem = f"{TAG}_{arm}_{seed}_w{width}"
    return ROOT / "weights" / f"{stem}.pt", ROOT / "weights" / f"{stem}_resume.pt", R / f"{stem}_curve.csv"


def model_for(arm, width, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return BoundaryCorrector(width, arm).to(device="cuda", memory_format=torch.channels_last_3d)


@torch.inference_mode()
def score(model, data):
    rows = []
    for j in range(1, 10):
        for indices in torch.arange(len(data.cases), device="cuda").split(BATCH):
            inputs, target, parent, older, applied, residual = data.batch(indices, j)
            correction = model(inputs)
            error = correction-target
            # Earlier error is identical in this common-history assay. A previous applied
            # correction is the available state in both arms when estimating the change.
            first_change = correction[:, :, :5].mean(2,keepdim=True)-older[:, :, -5:].mean(2,keepdim=True)
            same_history_change = applied[:, :, :5].mean(2,keepdim=True)-older[:, :, -5:].mean(2,keepdim=True)
            true_change = target[:, :, :5].mean(2,keepdim=True)-(older+parent)[:, :, -5:].mean(2,keepdim=True)
            stats = (mean_sq(error),mean_sq(residual),mean_sq(oscillation(error)),mean_sq(oscillation(residual)),
                     mean_sq(first_change-true_change),mean_sq(same_history_change-true_change))
            for idx, values in zip(indices.tolist(),torch.stack(stats,dim=1).cpu().tolist()):
                file, origin, re = data.cases[idx]
                rows.append(dict(file=file, origin=origin,condition=re,t=j*20,
                                 **dict(zip(("mse","baseline","within","baseline_within","change","change_base"),values))))
    return pd.DataFrame(rows)


def summarize(data):
    fields = ["mse","baseline","within","baseline_within","change","change_base"]
    x = data.groupby(["condition", "file"])[fields].mean().groupby(level=0).mean().mean()
    return dict(mse=x.mse,gain=100*(1-x.mse/x.baseline),within_pp=100*(x.baseline_within-x.within)/x.baseline,
                boundary_gain=100*(1-x.change/x.change_base))


def train(arm, width, seed, fit, dev):
    plan = schedule(fit, seed)
    digest = hashlib.sha256(np.stack([np.stack(p) for p in plan]).tobytes()).hexdigest()
    cfg = dict(arm=arm, width=width, seed=seed, steps=STEPS, batch=BATCH, schedule=digest,
               source=sha(Path(__file__)), fit=fit.digest, dev=dev.digest)
    net = model_for(arm, width, seed)
    cfg["params"] = sum(v.numel() for v in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=1.e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=.00005)
    chosen, last, log = checkpoint_paths(arm, seed, width)
    start, best, elapsed, curve = 0, np.inf, 0., []
    if last.exists():
        ck = torch.load(last, map_location="cpu")
        assert ck["config"]==cfg
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["rng"])
        torch.cuda.set_rng_state_all(ck["cuda_rng"])
        start, best, elapsed, curve = [ck[k] for k in ("step","best","seconds","curve")]
    tick = perf_counter()
    losses=[]
    for step, (ids, window) in enumerate(plan[start:],start+1):
        x, label, *_ = fit.batch(torch.as_tensor(ids, device="cuda"), torch.as_tensor(window, device="cuda"))
        opt.zero_grad(set_to_none=True)
        loss = (net(x)-label).square().mean()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        losses.append((float(loss.detach()),float(norm)))
        if step%80==0:
            elapsed += perf_counter()-tick
            result = summarize(score(net,dev))
            train_mse, grad = np.mean(losses,axis=0)
            curve.append(dict(step=step,seconds=elapsed,train_mse=train_mse,grad=grad,**result))
            if result["mse"] < best:
                best = result["mse"]
                atomic_save(dict(config=cfg,step=step,model=net.state_dict(),dev=result),chosen)
            atomic_save(dict(config=cfg,step=step,best=best,curve=curve,seconds=elapsed,model=net.state_dict(),
                             optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state_all()),last)
            pd.DataFrame(curve).to_csv(log,index=False)
            print(arm,seed,width,step,result,flush=True)
            losses.clear()
            tick=perf_counter()


if __name__=="__main__":
    from reliability.backbone import configure
    configure()
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("train","score"))
    p.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    p.add_argument("--widths",nargs="+",type=int,default=(12,))
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    a=p.parse_args()
    std=torch.load(CHECKPOINT,map_location="cpu")["normalization"]["std"].cuda()
    for seed in a.seeds:
        fit,dev=[Trajectories(seed,k,std) for k in ("fit","dev")]
        for width in a.widths:
            for arm in a.arms:
                if a.task=="train":
                    train(arm,width,seed,fit,dev)
                else:
                    saved,resume,_=checkpoint_paths(arm,seed,width)
                    assert torch.load(resume,map_location="cpu")["step"]==STEPS
                    ck=torch.load(saved,map_location="cpu")
                    assert ck["config"]["dev"]==dev.digest
                    net=model_for(arm,width,seed)
                    net.load_state_dict(ck["model"])
                    df=score(net.eval(),dev).assign(weight_sha256=sha(saved))
                    df.to_csv(R/f"{TAG}_{arm}_{seed}_w{width}.csv.gz",index=False)
                    print(arm,seed,width,summarize(df),flush=True)
