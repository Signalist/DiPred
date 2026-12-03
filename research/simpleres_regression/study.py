"""Matched regression fits and a selection-only freeze."""
import argparse
import json
import pandas as pd
import torch
from reliability.backbone import configure
from research.diffusion_ts.data import load_simple
from research.residual_20to20.data import digest
from research.structured_residual.train import batches
from .data import CACHE, CFG, OUT, ids_for, save, subset, train_data
from .model import build, delta


@torch.no_grad()
def score(model, kind, data, mean, scale):
    rows = []
    for h,b,y in zip(*(x.split(12) for x in data[:3])):
        d = delta(model,kind,h,b,mean,scale)
        r = y-b
        rows.append(torch.stack([r.square(),d.square(),2*r*d,(d-r).square()],-1).mean((1,2,3,4)))
    return dict(zip(("native","Q","A","mse"),torch.cat(rows).double().mean(0).tolist()))


def run(arm, seed, full, val):
    kind,obj,design = arm.split(".")
    trace = OUT/f"{arm}-{seed}.csv"
    weights = OUT/f"{arm}-{seed}.pt"
    if trace.exists() and weights.exists() and (CACHE/f"{arm}-{seed}-last.pt").exists():
        return pd.read_csv(trace)
    fit = subset(full,ids_for(full,design))
    if design in ("few3","few6","many3"):
        source = subset(full,ids_for(full,"few3"))
        moments = torch.cat([source[0],source[2]],2)
        mean = moments.mean((0,2,3,4),keepdim=True)
        scale = moments.std((0,2,3,4),keepdim=True)
    else:
        _,mean,scale,_ = load_simple(42,"cuda")
    h,b,y = fit[:3]
    target = y-b
    factor = (target/scale).square().mean() / target.square().mean()
    torch.manual_seed(seed)
    model = build(kind)
    opt = torch.optim.AdamW(model.parameters(),lr=.0007,weight_decay=.0001)
    schedule = batches(seed,len(h),300)+batches(seed+1103,len(h),600)
    log, best = [], float("inf")
    for step,ix in enumerate(schedule,1):
        ix = ix.cuda()
        est = delta(model,kind,h[ix],b[ix],mean,scale)
        loss = ((est/scale-target[ix]/scale).square().mean() if obj=="norm"
                else (est-target[ix]).square().mean()*factor)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step in CFG["checkpoints"]:
            for role,data in [("fit",fit),("selection",val)]:
                metrics = score(model,kind,data,mean,scale)
                log.append(dict(arm=arm,seed=seed,step=step,role=role,windows=len(data[0]),
                                physical_factor=factor.item(),**metrics))
            if metrics["mse"] < best:
                best = metrics["mse"]
                torch.save(dict(model=model.state_dict(),kind=kind,step=step,mean=mean.cpu(),
                                scale=scale.cpu(),seed=seed,design=design),weights)
            if step==900:
                torch.save(dict(model=model.state_dict(),kind=kind,step=step,mean=mean.cpu(),
                                scale=scale.cpu(),seed=seed,design=design),CACHE/f"{arm}-{seed}-last.pt")
    frame = pd.DataFrame(log)
    frame.to_csv(trace,index=False)
    print(arm,seed, len(h),"best val",best,"last",metrics["mse"],flush=True)
    return frame


def main():
    configure()
    full,val = train_data()
    scores = {}
    for arm in CFG["pilot"]:
        trace = run(arm,42,full,val)
        if arm.endswith(("sparse","dense")):
            scores[arm] = trace.query("role=='selection'").mse.min()
    winner = min(scores,key=scores.get)
    for seed in CFG["seeds"][1:]:
        run(winner,seed,full,val)
    save(OUT/"lock.json",dict(winner=winner,scores=scores,protocol_sha256=digest(OUT.parent/"protocol.json"),
                              weights={str(s):digest(OUT/f"{winner}-{s}.pt") for s in CFG["seeds"]}))
    print("LOCK",winner,scores,flush=True)


if __name__ == "__main__":
    main()
