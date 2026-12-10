"""Time already loaded heads on the same cached real issue without Native reruns."""

from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from fit_dynamic import setup
from fit_phase import save, trusted
from fit_split_state import HERE, OUT as FIT
from issue_anchor import data, load_bundle
from kinematics_data import digest
from split_field_net import StateCorrector
from split_state_data import FROZEN, assemble

OUT=HERE/"timing"
MODES=("parallel_native","one_native","four_native")


@torch.inference_mode()
def run():
    r,x,stamp=data("simulation")
    sel=r.index[r.domain.eq("numerical_cylinder") & r.rate.eq(2)].to_numpy()[:8]
    assert len(sel)==8
    released,_=load_bundle("simulation",stamp)
    p,_=assemble(r,x,released,sel,stamp,"deployment","simulation",x)
    variants={}
    links={}
    for arm in MODES:
        path=FIT/str(FROZEN)/"deployment"/arm
        trusted(path,"step480.pt")
        model=StateCorrector().cuda().eval()
        model.load_state_dict(torch.load(path/"step480.pt",map_location="cpu",weights_only=True))
        variants[arm]=model
        links[arm]=digest(path/"step480.pt")
    indices=torch.arange(len(sel),device=p.centre.device)
    swap=indices.flip(0)
    changed=p.native.clone()
    changed[:,:,10:]=changed[:,:,10:].flip(2)
    alternate=replace(p,native=changed)
    invariants={}
    for arm,net in variants.items():
        before=net(p,indices,arm)[0]
        temporal=net(alternate,indices,arm)[0]
        reordered=net(p,swap,arm)[0].flip(0)
        torch.testing.assert_close(before[:,:,:10],temporal[:,:,:10],atol=2e-7,rtol=2e-6)
        torch.testing.assert_close(before,reordered,atol=2e-7,rtol=2e-6)
        invariants[arm]=dict(early_preserved_max=float((before[:,:,:10]-temporal[:,:,:10]).abs().max()),
                             reordered_max=float((before-reordered).abs().max()))
    rng=np.random.default_rng(373)
    scores=[]
    for n in (1,8):
        idx=torch.arange(n,device=p.centre.device)
        for arm,net in variants.items():
            for _ in range(8):
                net(p,idx,arm)
        torch.cuda.synchronize()
        for repeat in range(40):
            for arm in rng.permutation(MODES):
                start=perf_counter()
                variants[arm](p,idx,arm)
                torch.cuda.synchronize()
                elapsed=perf_counter()-start
                scores.append(dict(arm=arm,batch=n,trial=repeat,seconds=elapsed))
    OUT.mkdir(exist_ok=True)
    t=pd.DataFrame(scores)
    t.to_csv(OUT/"warm_readout.csv",index=False)
    stats=t.groupby(["batch","arm"]).seconds.agg(median="median",p90=lambda s:s.quantile(.9)).reset_index()
    stats.to_csv(OUT/"summary.csv",index=False)
    print(stats.to_string(index=False),flush=True)
    save(OUT,device=torch.cuda.get_device_name(),timing=digest(Path(__file__)),includes_head_weight_loading=False,
         code_and_weights=links,source=stamp,causality_and_sample_isolation=invariants,examples=r.iloc[sel].input_sha256.tolist(),
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    setup()
    run()
