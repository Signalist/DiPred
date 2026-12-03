"""Replay the PDF closed loop and isolate history acquisition at the same physical target."""
import io
import json
import tarfile
import numpy as np
import pandas as pd
import torch
from reliability.backbone import configure
from research.structured_residual.core import Corrector, Native, correction
from research.structured_residual.data import load_cases
from research.residual_20to20.data import digest
from .data import CACHE, CFG, OUT, RAW, ROOT, save
from .metrics import rows

RELEASE = ROOT/"research/structured_residual/results/release"


def member(archive,name):
    with tarfile.open(archive) as stream:
        return io.BytesIO(stream.extractfile(name).read())


def old(seed):
    archive = RELEASE/f"formal-{seed}.tar.gz"
    prefix = f"formal/{seed}/C0-0/"
    state = torch.load(member(archive,prefix+"model.pt"),map_location="cuda")
    model = Corrector("C").cuda().eval()
    model.load_state_dict(state["model"])
    return model,state["mean"],state["scale"]


@torch.no_grad()
def main():
    configure()
    native = Native()
    cases,_ = load_cases(RAW,"development","cuda")
    metrics, structure, verify = [], [], []
    for start in range(0,len(cases),16):
        meta = [row for row,_ in cases[start:start+16]]
        fields = torch.stack([x for _,x in cases[start:start+16]])
        h0 = fields[:,:,:20]
        paths = {}
        for policy in ("native","fresh"):
            history = h0
            blocks = []
            for w in range(30):
                h = fields[:,:,20*w:20*w+20].contiguous() if policy=="fresh" else history
                b = native(h)
                r = fields[:,:,20*w+20:20*w+40]-b
                blocks.append((h,b,r))
                for i,m in enumerate(meta):
                    v = r[i].double()
                    structure.append(dict(policy=policy,block=w+1,file=m["file"],start=m["start"],
                        energy=v.square().mean().item(),common=v.mean(1).square().mean().item(),
                        adjacent_diff=v.diff(dim=1).square().mean().item(),
                        spatial_dx=v.diff(dim=-1).square().mean().item()))
                history = b
            paths[policy]=blocks
        for seed in CFG["seeds"]:
            model,mean,scale = old(seed)
            history = h0
            archive = RELEASE/f"formal-{seed}.tar.gz"
            expected = np.load(member(archive,f"formal/{seed}/C0-0/closed_loop.npz"))["mse"]
            for w in range(30):
                y = fields[:,:,20*w+20:20*w+40]
                b = native(history)
                d = correction(model,h0,history,b,mean,scale)
                p = b+d
                score = (p-y).square().mean((-1,-2)).transpose(1,2).cpu().numpy()
                err = np.max(abs(score-expected[start:start+len(meta),20*w:20*w+20]))
                verify.append(dict(seed=seed,batch=start,block=w+1,max_mse_difference=float(err)))
                base = paths["native"][w][1]
                for name,r,dd in [("own_step",y-b,d),("free_rollout",y-base,p-base)]:
                    metrics.append(rows(meta,r,dd,method=name,seed=seed,block=w+1))
                for policy,blocks in paths.items():
                    h,b,r = blocks[w]
                    anchor = h0 if policy=="native" else h
                    variants = [(policy,anchor)]
                    if policy=="native":
                        variants.append(("native_reset_anchor",h))
                    for name,initial in variants:
                        d = correction(model,initial,h,b,mean,scale)
                        metrics.append(rows(meta,r,d,method=name,seed=seed,block=w+1))
                history = p
    audit = pd.DataFrame(verify)
    audit.to_csv(OUT/"history-replay.csv",index=False)
    raw = pd.concat(metrics)
    raw.to_csv(OUT/"history-windows.csv.gz",index=False)
    pd.DataFrame(structure).to_csv(OUT/"history-structure.csv.gz",index=False)
    summary = raw.groupby(["method","block"])[["native","mse","Q","A"]].mean()
    summary.to_csv(OUT/"history-block.csv")
    print("maximum replay deviation",audit.max_mse_difference.max(),flush=True)
    assert audit.max_mse_difference.max() < 1e-8


if __name__=="__main__":
    main()
