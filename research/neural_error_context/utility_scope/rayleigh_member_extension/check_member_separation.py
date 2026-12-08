"""Quantify continuous-valued diversity of the new members at matched starts."""

from prepare_members import HERE, OUT as CACHE

import numpy as np
import pandas as pd
import torch

from context_data import load_groups
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from kinematics_data import digest

OUT = HERE/"support_separation"


def normalized_nearest(points,family,drop_self):
    flat = points.reshape(len(points),-1).double()
    reference = family.reshape(len(family),-1).double()
    sq = torch.cdist(flat,reference)/flat.shape[1]**.5
    if drop_self:
        sq.fill_diagonal_(torch.inf)
    closest = sq.min(1).values
    base = flat.square().mean(1).sqrt()
    return closest.numpy(),(closest/base.clamp_min(1e-15)).numpy()


def run():
    OUT.mkdir(exist_ok=True)
    trusted(CACHE,"velocity_bank.pt")
    new = pd.read_csv(CACHE/"windows.csv.gz")
    extra = torch.load(CACHE/"velocity_bank.pt",map_location="cpu",weights_only=True)
    (src,old),_,cfg,identity = load_groups(with_shear=False)
    source = src[src.domain.eq("rayleigh_benard") & src.panel.eq("canonical")]
    collected = []
    akey = cfg["anchor"]
    for (file,origin),rr in new.groupby(["file","origin"]):
        previous = source[source.file.eq(file) & source.origin.eq(origin)]
        i,j = previous.index.to_numpy(),rr.index.to_numpy()
        assert len(i)==len(j)==3
        assert set(previous.member).isdisjoint(rr.member)
        for s,test,fields,ref,xref,ix in (("held_out_source_members",rr,extra,previous,old,j),
                                          ("registered_source_members",previous,old,previous,old,i)):
            other = ref.index.to_numpy()
            dist,rel = normalized_nearest(fields["x"][ix],xref["x"][other],s=="registered_source_members")
            ydiff,rely = normalized_nearest(fields["y"][ix],xref["y"][other],s=="registered_source_members")
            mse = lambda v:v.square().mean((1,2,3,4)).numpy()
            collected.append(test[["file","member","origin","input_sha256"]].assign(
                bank=s,nearest_obs_rms=dist,relative_obs_rms=rel,
                nearest_target_rms=ydiff,relative_target_rms=rely,
                anchor_risk=mse(fields["y"][ix]-fields[akey][ix]),native_risk=mse(fields["y"][ix]-fields["native"][ix])))
    result = pd.concat(collected,ignore_index=True)
    assert np.isfinite(result.select_dtypes("number").to_numpy()).all()
    result.to_csv(OUT/"distances.csv.gz",index=False,compression=GZIP)
    val = ["nearest_obs_rms","relative_obs_rms","nearest_target_rms","relative_target_rms","anchor_risk","native_risk"]
    result.groupby(["bank","file"])[val].mean().groupby(level=0).mean().to_csv(OUT/"summary.csv")
    save(OUT,code=digest(HERE/"check_member_separation.py"),source=digest(CACHE/"receipt.json"),data=identity,
         already_registered_source_only=True,posthoc_target_distance=True,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    setup()
    run()
