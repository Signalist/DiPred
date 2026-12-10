"""Re-run the historical FrameHead factor with its original patch training recipe."""
import argparse
import csv
import time
from dataclasses import asdict

import numpy as np
import torch

from research.temporal_residual.data import simple
from research.temporal_residual.neural import FrameHead, bank, geometry
from .cl_model import Arm
from .cl_source import SEEDS, save_atomic
from .cl_train import RESULTS, gradient_stats


def reproduce(seed, steps):
    data = bank("fit", simple(seed))
    for variant, weight, shuffled in [
        ("historical-local", 0, False), ("historical-local", .005, False),
        ("historical-local", .05, False), ("historical-local", .2, False),
        ("historical-local", .05, True), ("historical-state", 0, False),
        ("historical-state", .05, False),
    ]:
        eid = f"reproduction-{variant}-{weight:g}-{int(shuffled)}-{seed}"
        cp = RESULTS / f"{eid}.pt"
        if cp.exists():
            continue
        RESULTS.mkdir(parents=True, exist_ok=True)
        head_kind = "local" if variant.endswith("local") else "state"
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        permutation = torch.Generator(device="cuda").manual_seed(seed + 7919)
        net = FrameHead(head_kind).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.0001)
        metrics = []
        t0 = time.monotonic()
        for i in range(1, steps+1):
            ids = rng.integers(len(data[0]), size=8)
            row, col = rng.integers(0,17), rng.integers(0,41)
            x,p,d,e = [v[ids,:,:,row:row+16,col:col+24] for v in data]
            out,z = net(x,p,d)
            fit = ((e-out)/.02)[:,:,:,1:-1,1:-1].square().mean()
            label = geometry(e)
            if shuffled:
                order = torch.randperm(20, generator=permutation, device="cuda")
                label = label[:,order][:,:,order]
            gram_loss = (geometry(z)-label).square().mean()
            stat = gradient_stats(fit,gram_loss,tuple(net.encode.parameters())) if i in (1,100,300,steps) else {}
            opt.zero_grad(set_to_none=True)
            (fit+weight*gram_loss).backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            if not torch.isfinite(norm):
                raise FloatingPointError((eid,i))
            opt.step()
            metrics.append(dict(training_step=i,prediction_loss=float(fit),cl_loss=float(gram_loss),
                                total_gradient=float(norm),**stat))
        with (RESULTS/f"{eid}.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,list(metrics[0]))
            writer.writeheader()
            writer.writerows(metrics)
        arm = Arm("gram", weight=weight, variant=variant, random=shuffled)
        n = sum(p.numel() for p in net.parameters())
        config = dict(seed=seed, stage="reproduction", arm=asdict(arm), parameter_count=n,
                      training_parameter_count=n, training_time=time.monotonic()-t0,steps=steps,
                      backbone_calls=0)
        save_atomic(dict(config=config,weights={k:v.cpu() for k,v in net.state_dict().items()}),cp)
        print(eid,config["training_time"],metrics[-1],flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    p.add_argument("--steps",type=int,default=600)
    a=p.parse_args()
    for seed in a.seeds:
        reproduce(seed,a.steps)
