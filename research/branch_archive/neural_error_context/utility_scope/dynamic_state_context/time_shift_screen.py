"""Measure held dynamic leverage of small time displacements of issued fields."""

from dynamic_corrector import RECEIVER_PATH, package

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from context_data import CASE, load_groups, rng_weights
from fit_dynamic import setup
from fit_phase import GZIP, save
from kinematics_data import digest
from score_phase import pairs

HERE = Path(__file__).resolve().parent
OUT = HERE/"time_shift"
BLOCK = 5
LIMIT = 2.
ARMS = ("native","native_misaligned","receiver","receiver_misaligned","history","receiver_amplitude")


def center(x):
    return x-x.mean(2,keepdim=True)


def drop_level(x,level):
    size = x.size(0)
    a,b = (p.reshape(size,-1) for p in (x,level))
    coeff = (a*b).sum(1)/b.square().sum(1).clamp_min(1e-18)
    return x-coeff[:,None,None,None,None]*level


def tangent(x):
    edge = torch.cat((x[:,:,:1],x,x[:,:,-1:]),dim=2)
    return drop_level(center((edge[:,:,2:]-edge[:,:,:-2])*.5),center(x))


def blocks(dx,level=None):
    chunks = []
    for i in range(0,20,BLOCK):
        window = torch.zeros_like(dx)
        window[:,:,i:i+BLOCK] = dx[:,:,i:i+BLOCK]
        shape = center(window)
        chunks.append(drop_level(shape,level) if level is not None else shape)
    return torch.stack(chunks,dim=1)


@torch.inference_mode()
def components(rows,fields,anchor):
    legal = {k:v for k,v in fields.items() if k!="y"}
    receiver = package(rows,legal,anchor).base.double()
    err = (fields["y"].to(receiver)-receiver)
    arr = {"native":legal["native"].to(receiver),"receiver":receiver,"history":legal["strict_history"].to(receiver)}
    d = {}
    for name,v in arr.items():
        level = center(v)
        direction = tangent(v)
        actual = blocks(direction,level)
        d[name] = actual
        if name in ("native","receiver"):
            shifted = blocks(direction.roll(BLOCK,2),level)
            norm = lambda z: z.square().mean((2,3,4,5),keepdim=True).clamp_min(1e-24).sqrt()
            d[f"{name}_misaligned"] = shifted*(norm(actual)/norm(shifted))
    d["receiver_amplitude"] = blocks(center(receiver))
    size = len(receiver)
    target = err.reshape(size,-1,1)
    baseline = dict(mse=err.square().mean((1,2,3,4)).cpu().numpy(),
                    dynamic=center(err).square().mean((1,2,3,4)).cpu().numpy())
    for arm in ARMS:
        subspace = d[arm].reshape(size,4,-1)
        g = torch.bmm(subspace,subspace.transpose(1,2))/target.size(1)
        dot = torch.bmm(subspace,target).squeeze(2)/target.size(1)
        yield arm,g.cpu().numpy(),dot.cpu().numpy(),baseline


def best(g,b):
    return (np.linalg.pinv(g,rcond=1e-8) @ b[...,None]).squeeze(-1)


def feasible(x):
    ratio = np.abs(x).max(axis=-1,keepdims=True)/LIMIT
    return x/np.maximum(1.,ratio)


def report(rows,arm,gram,b,c,coeff,norm):
    a = {"frozen_receiver":np.zeros_like(b),"offline_tangent_span":coeff,
         "offline_bounded_tangent":feasible(coeff),"source_fixed":np.broadcast_to(norm,b.shape)}
    material = []
    for method,x in a.items():
        gain = 2*(x*b).sum(1)-np.einsum("ni,nij,nj->n",x,gram,x)
        baseline = {k:c[k]-gain for k in ("mse","dynamic")}
        material.append(rows[CASE].assign(direction=arm,length=method,gain=gain,**baseline,
                **{f"coef{i+1}":q for i,q in enumerate(x.T)}))
    return pd.concat(material,ignore_index=True)


def score(raw):
    rng = np.random.default_rng(45103)
    metrics = ("mse","dynamic")
    out = []
    for info,part in raw.groupby(["phase","domain","panel","rate"]):
        fields = {k:q.groupby("file")[list(metrics)].mean() for k,q in part.groupby(["direction","length"])}
        for (arm,method),a in fields.items():
            if method=="frozen_receiver":
                continue
            choices = [("receiver","frozen_receiver")]
            if arm in ("native","receiver"):
                choices.extend(((f"{arm}_misaligned",method),("history",method),("receiver_amplitude",method)))
            for test in choices:
                for metric in metrics:
                    v = pairs(a,fields[test],metric,rng)
                    if v:
                        out.append(dict(zip(("phase","domain","panel","rate"),info),direction=arm,length=method,
                                        reference=test[0],reference_length=test[1],metric=metric,**v))
    return pd.DataFrame(out)


def run():
    OUT.mkdir(exist_ok=True)
    (source,fields),held,fixed,identity = load_groups(with_shear=True)
    anchor = fixed["anchor"]
    training = {}
    src_weight = rng_weights(source)/source.domain.map(fixed["fixed_risk"]).to_numpy()
    outputs = []
    for arm,g,b,c in components(source,fields,anchor):
        x = feasible(best((g*src_weight[:,None,None]).mean(0),(b*src_weight[:,None]).mean(0)))
        training[arm] = x.tolist()
        outputs.append(report(source,arm,g,b,c,best(g,b),x))
    for rows,fields in held:
        for arm,g,b,c in components(rows,fields,anchor):
            outputs.append(report(rows,arm,g,b,c,best(g,b),training[arm]))
    raw = pd.concat(outputs,ignore_index=True)
    columns = ["mse","dynamic","gain","coef1","coef2","coef3","coef4"]
    assert np.isfinite(raw[columns].to_numpy()).all() and raw.dynamic.min()>-1e-10
    raw.to_csv(OUT/"risks.csv.gz",index=False,compression=GZIP)
    score(raw).to_csv(OUT/"paired.csv",index=False)
    save(OUT,definition=digest(HERE/"TIME_SHIFT.md"),code=digest(HERE/"time_shift_screen.py"),data=identity,
         receiver=digest(RECEIVER_PATH/"receipt.json"),source_coefficients=training,
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    setup()
    run()
