"""Diagnose local action directions at the same physical receiver forecast."""

from native_jvp import RESPONSES, centered

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cache_sensitivity import HERE, roster
from context_data import CASE
from dynamic_corrector import RECEIVER_PATH, package
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from kinematics_data import digest
from score_sensitivity import match, orientation_score

TILE_H = 8
TILE_W = 16
LEADS = 5
T = 20


def regions(field):
    n,c,t,h,w = field.shape
    assert t==T and h%TILE_H==w%TILE_W==0
    return field.reshape(n,c,t//LEADS,LEADS,h//TILE_H,TILE_H,w//TILE_W,TILE_W).permute(0,4,6,2,1,3,5,7)


def restore(tiles):
    n,h,w,k,c,l,y,x = tiles.shape
    return tiles.permute(0,4,3,5,1,6,2,7).reshape(n,c,k*l,h*y,w*x)


def gain_basis(d,r):
    local = regions(d)
    y = regions(centered(r))
    axes = (4,5,6,7)
    dot = (local*y).sum(axes)
    diagonal = local.square().sum(axes)
    level = local.sum(5).flatten(4)
    gram = torch.diag_embed(diagonal)-torch.einsum("nhwkc,nhwlc->nhwkl",level,level)/T
    volume = local.shape[4]*T*local.shape[6]*local.shape[7]
    return gram/volume,dot/volume


def assemble(d,weight):
    return centered(restore(regions(d)*weight[...,None,None,None,None]))


def gain(gram,dot,coeff):
    align = 2*(dot*coeff).sum(-1)
    power = torch.einsum("nhwi,nhwij,nhwj->nhw",coeff,gram,coeff)
    avg = lambda q:q.mean((1,2))
    return avg(align-power),avg(align),avg(power)


def solve(gram,dot):
    return (torch.linalg.pinv(gram,rcond=1e-8)@dot[...,None])[...,0]


def run(profile):
    folder = HERE/profile
    out = HERE/f"{profile}_local"
    out.mkdir(exist_ok=True)
    inc = trusted(folder,"response.pt")
    cache = torch.load(folder/"response.pt",map_location="cpu",weights_only=True)
    groups,fixed,_ = roster(profile)
    keys = pd.read_csv(folder/"inputs.csv.gz")
    assert keys.input_sha256.tolist()==[v for rows,_ in groups for v in rows.input_sha256]
    assert inc["actual_inputs"]==len(keys)
    result = []
    k = 0
    for rows,v in groups:
        directions = match({a:cache[a][k:k+len(rows)] for a in RESPONSES})
        k += len(rows)
        with torch.inference_mode():
            b = package(rows,{key:value for key,value in v.items() if key!="y"},fixed["anchor"]).base.cpu()
        e = (v["y"]-b).double()
        y = centered(e)
        window = e.square().mean((1,2,3,4))
        dynamic = y.square().mean((1,2,3,4))
        for arm,d in directions.items():
            g,a = gain_basis(d,e)
            q = solve(g,a)
            max_per_tile = q.abs().amax(-1,keepdim=True)
            limited = q/torch.maximum(q.new_tensor(1.),max_per_tile/2)
            for name,coeff in (("offline_local_line",q),("offline_local_bounded",limited)):
                net,alignment,energy = gain(g,a,coeff)
                truth = assemble(d,coeff)
                actual = (e.square()-(e-truth).square()).mean((1,2,3,4))
                torch.testing.assert_close(net,actual,atol=1e-9,rtol=3e-6)
                result.append(rows[CASE].assign(arm=arm,kind=name,mse=(window-net).numpy(),
                    dynamic=(dynamic-net).numpy(),receiver=window.numpy(),receiver_dynamic=dynamic.numpy(),
                    gain=net.numpy(),alignment=alignment.numpy(),action_energy=energy.numpy(),
                    coef_absmax=coeff.abs().amax((1,2,3)).numpy()))
    raw = pd.concat(result,ignore_index=True)
    base = raw[raw.arm.eq("signed")].assign(arm="receiver",mse=lambda x:x.receiver,dynamic=lambda x:x.receiver_dynamic)
    full = pd.concat((raw,base),ignore_index=True)
    assert np.isfinite(full[["mse","dynamic","gain","alignment","action_energy"]].to_numpy()).all()
    full.to_csv(out/"risks.csv.gz",index=False,compression=GZIP)
    orientation_score(full).to_csv(out/"paired.csv",index=False)
    save(out,definition=digest(HERE/"LOCAL_RESPONSE.md"),code=digest(Path(__file__)),cache=digest(folder/"receipt.json"),
         receiver=digest(RECEIVER_PATH/"receipt.json"),new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile",choices=("screen","full"),default="screen")
    args = p.parse_args()
    setup()
    torch.set_num_threads(2)
    run(args.profile)
