"""Deploy a free-running spatial correction with one Native trajectory per window."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from blend_data import read_native
from episode_data import Support
from fit_anchor import packet
from fit_coverage import SEED, load_head
from fit_dynamic import setup
from fit_split_state import OUT, SEEDS, predict
from fit_training_clock import ORDER, OUT as CLOCK
from history_basis import XOnlyCenter
from infer_blend import apply as prior_readout, tensors
from infer_clock import history_packet
from infer_staged_phase import pack
from issue_anchor import data, load_bundle
from kinematics_data import digest
from prepare_members import issue, hash_array
from revision_data import ReferenceIssue
from second_history import SECOND
from split_field_net import ARMS, inputs
from split_state_data import FROZEN, PRIOR, assemble, frozen_fields


@torch.inference_mode()
def prepare(observed,rate,twin_needed):
    if observed.ndim!=5 or observed.shape[1:]!=(2,20,32,64) or not len(observed) or not observed.isfinite().all():
        raise ValueError("Expected a finite physical velocity tensor [N,2,20,32,64].")
    if rate not in (1,2):
        raise ValueError("The rate must match one of the two fit protocols.")
    x=observed.float().contiguous().cpu()
    r=pd.DataFrame({"rate":[rate]*len(x)})
    torch.cuda.synchronize()
    start=perf_counter()
    support=Support()
    h_=history_packet(x,r,XOnlyCenter(),support)
    base=h_.anchor.cpu()
    history=tensors(h_,x,rate,base,base)
    h=prior_readout(history,"history_signed",SEED)["forecast"]
    twin=prior_readout(history,"history_signed",SECOND)["forecast"] if twin_needed else h
    native,n=issue(x,ReferenceIssue(),support)
    assert n==4*len(x)
    native["x"]=x
    p=pack(r,native)
    model=load_head(p,CLOCK/str(SEED)/ORDER[2],480)
    staged=read_native(p,model)
    v=tensors(p,x,rate,base,staged)
    s=prior_readout(v,"signed",SEED)["forecast"]
    b=packet(v,dict(h=h,s=s))
    root=PRIOR/str(FROZEN)/"deployment"
    centre=frozen_fields(b,root,np.arange(len(x)))
    prepared=inputs(x,v["signed"],v["rate"],h,native["native"],twin,centre)
    torch.cuda.synchronize()
    return prepared,dict(native_denoises=n,seconds_prepare=perf_counter()-start,rate=rate,
                         frozen_weights={k:digest(root/k/"step480.pt") for k in ("scalar_mix","native_free","observation_only")})


@torch.inference_mode()
def readout(bundle,arm,seed):
    path=OUT/str(seed)/"deployment"/arm/"step480.pt"
    started=perf_counter()
    f,d,z=predict(bundle,arm,path)
    torch.cuda.synchronize()
    return dict(forecast=f.cpu(),frozen_split=bundle.centre.cpu(),state_norm=z.square().mean((1,3,4)).sqrt().cpu(),
                seconds_readout=perf_counter()-started,arm=arm,seed=seed,weights=digest(path))


def smoke(path):
    rows,raw,stamp=data("simulation")
    idx=int(rows.index[rows.domain.eq("numerical_cylinder") & rows.rate.eq(2)][0])
    observed=raw["x"][idx:idx+1]
    rate=int(rows.iloc[idx].rate)
    p,identity=prepare(observed,rate,False)
    official,_=load_bundle("simulation",stamp)
    q,_=assemble(rows,raw,official,np.asarray([idx]),stamp,"deployment","simulation",raw)
    cache_gap=float((p.centre-q.centre).square().mean().sqrt())
    assert cache_gap<1.5e-4
    records={}
    for arm in ("parallel_native","one_native","four_native"):
        actual=readout(p,arm,FROZEN)
        cached=readout(q,arm,FROZEN)
        diff=float((actual["forecast"]-cached["forecast"]).square().mean().sqrt())
        assert diff<1.5e-4,(arm,diff)
        records[arm]=dict(**{k:v for k,v in actual.items() if not torch.is_tensor(v)},live_cached_rms=diff)
    write(path,dict(observed_hash=hash_array(observed[0].contiguous()),raw_data=stamp,trained_heads=records,backbone=identity,
                    frozen_split_rms=cache_gap,code=digest(Path(__file__)),true_future_used=False,
                    new_native_denoises=4,new_confirmation_opened=0))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observed",type=Path,nargs="?")
    parser.add_argument("output",type=Path,nargs="?")
    parser.add_argument("--arm",choices=ARMS,default="four_native")
    parser.add_argument("--seed",choices=SEEDS,type=int,default=42)
    parser.add_argument("--rate",choices=(1,2),type=int,default=1)
    parser.add_argument("--smoke",type=Path)
    opt=parser.parse_args()
    setup()
    if opt.smoke:
        smoke(opt.smoke)
    else:
        if opt.observed is None or opt.output is None:
            parser.error("Supply observed and output paths or --smoke.")
        x=torch.load(opt.observed,weights_only=True,map_location="cpu")
        p,environment=prepare(x,opt.rate,ARMS[opt.arm][1]=="history")
        with opt.output.open("xb") as out:
            torch.save(dict(**readout(p,opt.arm,opt.seed),**environment),out)
