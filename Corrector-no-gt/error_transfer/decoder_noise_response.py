"""Fit a source-only control variate from paired members at exactly the same history."""
import argparse
import time

import pandas as pd
import torch
import torch.nn.functional as F

from .data import Episodes, ROOT, groups
from .decoder_error_state import asset
from .decoder_forecast import DecoderForecast
from .refinement_response import seeds_for
from wake_audit.evaluate import configure


def filename(seed):
    return ROOT/"weights"/f"decoder_noise_response_s{seed}.pt"


def member(model,h,seeds):
    native = model.base.gain.path.native
    net = native.native.net.net
    noises, first, last = [], [], []
    count = 0
    kernel = model.kernels["innovation_dir","change"]

    def input_hook(module,args):
        if count % 4 == 0:
            noises.append(args[0].flatten(1,2))

    def head_hook(module,args):
        nonlocal count
        if count % 4 in (0,3):
            target = first if count % 4 == 0 else last
            target.append(F.conv2d(args[0],kernel,padding=1))
        count += 1

    hook1 = net.register_forward_pre_hook(input_hook)
    hook2 = net.out.register_forward_pre_hook(head_hook)
    try:
        native.draw(h,seeds)
    finally:
        hook2.remove()
        hook1.remove()
    assert count == 4*len(h)
    return [torch.cat(v) for v in (noises,first,last)]


def patches(z):
    return F.unfold(z,3,padding=1).transpose(1,2)


def collect(model,ds,rows,seed,source):
    store = []
    for batch in groups(rows,4):
        x = ds.load(batch,80)[:,:,:20].contiguous()
        model.begin(x,80,[r["group"] for r in batch] if source else None)
        for t in range(0,80,20):
            h = model.base.gain.path.strong.h
            model.issue(t)
            if t not in (20,60):
                continue
            a,b = [member(model,h,seeds_for(batch,219771+seed+101*j,t)) for j in range(2)]
            # The same current history is supplied to both counterfactual
            # draws. Neither member is fed back or averaged for prediction.
            noise,first,target = [u-v for u,v in zip(a,b)]
            z = torch.cat((patches(noise),patches(first),target.flatten(2).transpose(1,2)),2)
            for r,block in zip(batch,z):
                # Spatially stratified identical sampling across the three heads.
                phase = (r["start"]+t//20)%4
                sample = block[phase::4].double()
                store.append((r,t,(sample.T@sample).cpu()))
    return store


def slices(name):
    return {"noise":slice(0,360),"start":slice(360,414),"joint":slice(0,414)}[name]


def run(seed):
    tic = time.perf_counter()
    model = DecoderForecast(seed,"innovation_dir")
    ds = Episodes("dipred","fit")
    held = set(torch.load(asset(seed),map_location="cpu")["calibration_files"])
    # One origin per file and two distinct post-first histories are sufficient
    # for this cheap source-only discriminator. No external data are accessed.
    rows = [v for v in ds.cases(80,"fit",seed) if v["start"]<220]
    chosen = {}
    for v in rows:
        chosen.setdefault(v["file"],v)
    if set(chosen)!={v["file"] for v in ds.rows}:
        rows = ds.cases(80,"fit",seed)
        for v in rows:
            chosen.setdefault(v["file"],v)
    raw = collect(model,ds,list(chosen.values()),seed,True)
    train = [(r,s) for r,t,s in raw if r["file"] not in held]
    counts = pd.Series([r["re"] for r,s in train]).value_counts()
    gram = sum(s/counts[r["re"]] for r,s in train)
    weights, results = {}, []
    for name in ("noise","start","joint"):
        ix = slices(name)
        xx = gram[ix,ix]
        scale = xx.diag().clamp_min(1.e-22).sqrt()
        gram_z = xx/scale[:,None]/scale[None]
        coef = torch.linalg.solve(gram_z+.05*torch.eye(len(xx),dtype=xx.dtype),
                                  gram[ix,-6:]/scale[:,None])/scale[:,None]
        weights[name] = coef.float()
        for r,t,m in raw:
            yy = m[-6:,-6:].diag()
            energy = (coef*(m[ix,ix]@coef)).sum(0)
            align = (coef*m[ix,-6:]).sum(0)
            for k in range(6):
                results.append(dict(file=r["file"],condition=r["re"],origin=r["start"],t=t,
                                    partition="held" if r["file"] in held else "fit",arm=name,mode=k,
                                    align=float(align[k]),energy=float(energy[k]),target=float(yy[k])))
    out = pd.DataFrame(results)
    out.to_csv(ROOT/"results"/f"decoder_noise_response_s{seed}.csv.gz",index=False)
    torch.save(dict(weights=weights,seed=seed,fit_files=sorted(set(chosen)-held),
                    validation_files=sorted(held),draws_per_counterfactual=2,window_leads=[20,60],
                    physical_origins=len(chosen),seconds=time.perf_counter()-tic),filename(seed))
    sums=out.groupby(["partition","arm","condition"])[["align","energy","target"]].sum()
    sums["explained"]=(2*sums["align"]-sums["energy"])/sums["target"]
    print(sums.groupby(["partition","arm"]).explained.agg(["mean","min","max"]).to_string(),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--seed",type=int,default=42)
    args=ap.parse_args()
    configure("cuda")
    with torch.inference_mode():
        run(args.seed)
