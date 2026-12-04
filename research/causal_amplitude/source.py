"""Fit amplitude readouts on trajectory-out-of-fold full-ridge errors in physical units."""
import argparse
import json
from pathlib import Path
import pandas as pd
import torch
from research.reset_innovation.common import (OUT as OLD, WORK as OLD_CACHE, WEIGHTS, previous,
    folds, path_stats, configure, rows, tape_file, digest, write_json, LinearHead)
from research.reset_innovation.matched import fits

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
CACHE = OLD_CACHE.parent / "causal-amplitude"
CONFIG = json.loads((HERE / "protocol.json").read_text())
CACHE.mkdir(exist_ok=True)

def columns(field):
    return field.flatten(1, 2).permute(0, 2, 3, 1).reshape(len(field), -1, 40)

def canon(v):
    sign = v.gather(0, v.abs().argmax(0, keepdim=True)).sign()
    return v * sign

def package(back, role):
    ck = previous(back)
    heads = {}
    fold_id = folds()
    if role == "fit":
        ix = list(range(1081)) + list(range(1481, 1521))
        g = [torch.load(path_stats(back, role, i), map_location="cuda")[ix][:, ix] for i in range(5)]
        for i in range(5):
            own = sum(g[j] for j in range(5) if j != i)
            # Remove global response scale from the ridge penalty; intercept absorbs centering.
            ratio = float(own[-40:, -40:].diagonal().mean() / own[0, 0])
            _, w, _ = next(fits(own, 1081, slice(1081, None), [ck["ridge"] * ratio]))
            heads[i] = LinearHead(dict(ck, coef=w.float().cpu())).cuda()
    else:
        heads[0] = LinearHead(ck).cuda()
    for row in rows(role):
        file = row["file"]
        t = torch.load(tape_file(role, file), map_location="cpu")
        w, b = t["w"].cuda(), t["b"][back].cuda()
        h, y = w[:-1], w[1:]
        prev = torch.cat([torch.zeros_like(b[:1]), h[1:] - b[:-1]])
        head = heads[fold_id[file] if role == "fit" else 0]
        corr = head(h, b, prev[:, None], None)
        corr[0].zero_()
        p = b + corr
        yield file, h, b, p, y

def inputs(h, b, p, prev_error, spatial):
    # Current full-ridge correction, latest observed two velocity components, local
    # source bias coordinate, and last revealed full-ridge error. No patch expansion.
    n = len(h)
    last = h[:, :, -1].permute(0, 2, 3, 1).reshape(n, -1, 2)
    site = spatial.reshape(1, -1, 1).expand(n, -1, -1)
    return torch.cat([torch.ones_like(site), site, last, columns(p-b), columns(prev_error)], -1)

def prepare(back):
    all_files = list(package(back, "fit"))
    es = [columns(y-p)[1:] for _, h, b, p, y in all_files]
    count = sum(map(len, es))
    mean_field = sum(e.double().sum(0) for e in es) / count
    *_, v = torch.linalg.svd(mean_field, full_matrices=False)
    spatial = (mean_field @ canon(v[:1].T)).float()
    g = torch.zeros(124, 124, device="cuda", dtype=torch.float64)
    folds_g = [torch.zeros_like(g) for _ in range(5)]
    for file, h, b, p, y in all_files:
        e = y-p
        x = inputs(h[1:], b[1:], p[1:], e[:-1], spatial)
        v = torch.cat([x, columns(e[1:])], -1).reshape(-1, 124).double()
        folds_g[folds()[file]].addmm_(v.T, v)
    g = sum(folds_g)
    scale = (g.diag()[:84]/g[0,0]).sqrt().clamp_min(1e-9)
    g /= float(g[0,0])
    xy = g[:84,84:]/scale[:,None]
    xx = g[:84,:84]/scale[:,None]/scale
    yy = g[84:,84:]
    def solve(d):
        penalty = torch.eye(d,device="cuda",dtype=g.dtype)*CONFIG["source_ridge"]
        penalty[0,0]=0
        return torch.linalg.solve(xx[:d,:d]+penalty,xy[:d])
    w, now = solve(84), solve(44)
    known = WEIGHTS/f"{back}-innovation1.pt"
    assert digest(known)==json.loads((OLD/"lock.json").read_text())["weights"][known.name]
    historical = torch.load(known,map_location="cuda")["right"].reshape(40,1).double()
    def modes(c):
        return canon(torch.linalg.eigh((c+c.T)/2)[1].flip(1))
    # Remove unrestricted feature/target means for direction discovery only.
    xyc = xy-xx[:,0:1]*xy[0:1]
    slope = w[1:].T@xyc[1:]
    bpred = modes(slope)
    centered = yy-torch.outer(xy[0],xy[0])
    sd = yy.diag().reshape(2,20).mean(1).sqrt().repeat_interleave(20)
    by = dict(historical=canon(historical/historical.norm()), variance=modes(centered)[:,:1],
              predictable=bpred[:,:1],predictable2=bpred[:,:2])
    unit = modes(centered/sd[:,None]/sd)[:,:1]
    static = mean_field.T@mean_field/len(mean_field)
    diag = []
    for name, basis in dict(by,standardized=unit).items():
        physical = canon(basis*sd[:,None]) if name=="standardized" else basis
        physical = torch.linalg.qr(physical).Q
        diag.append(dict(direction=name,rank=physical.shape[1],u_fraction=float(physical[:20].square().sum()/physical.shape[1]),
            constant_fraction=float(20*physical.reshape(2,20,-1).mean(1).square().sum()/physical.shape[1]),
            physical_energy=float((physical*(yy@physical)).sum()/yy.trace()),
            static_share_of_projection=float((physical*(static@physical)).sum()/(physical*(yy@physical)).sum()),
            cosine_old=float((physical[:,0]@by["historical"][:,0]).abs()),
            standardized_u_loading=float(unit[:20].square().sum()),sigma_u=float(sd[0]),sigma_v=float(sd[-1])))
    pd.DataFrame(diag).to_csv(OUT/f"directions-{back}.csv",index=False)
    save=dict(back=back,scale=scale,spatial=spatial,w=w,now=now,dirs=by,
              direct_axis=torch.nn.functional.normalize(w,dim=1),folds=folds())
    def cpu(obj):
        if isinstance(obj,torch.Tensor): return obj.cpu()
        if isinstance(obj,dict): return {k:cpu(v) for k,v in obj.items()}
        return obj
    torch.save(cpu(save),OUT/f"source-{back}.pt")
    print("crossfit",back,len(all_files),count,diag,flush=True)

if __name__=="__main__":
    configure()
    with torch.inference_mode():
        import sys
        prepare(sys.argv[1])
