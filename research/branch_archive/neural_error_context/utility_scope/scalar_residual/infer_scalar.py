"""Issue a learned field correction after one frozen DiPred scalar point."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from episode_data import Support
from fit_anchor import packet
from fit_dynamic import setup
from history_basis import XOnlyCenter
from infer_anchor import infer as scalar_infer
from infer_blend import tensors
from infer_clock import history_packet
from issue_anchor import data, load_bundle
from kinematics_data import digest
from prepare_members import hash_array
from train_scalar import ANCHOR, ARMS, FROZEN, OUT, SEEDS, field_prediction, frozen_point


@torch.inference_mode()
def prepare(x, rate):
    if x.ndim!=5 or x.shape[1:]!=(2,20,32,64) or not len(x) or not x.isfinite().all():
        raise ValueError("Expected a finite physical velocity tensor [N,2,20,32,64].")
    x=x.float().contiguous().cpu()
    t=perf_counter()
    scalar=scalar_infer(x,rate,"scalar_mix",FROZEN)
    raw_history=history_packet(x,pd.DataFrame({"rate":[rate]*len(x)}),XOnlyCenter(),Support())
    hidden=tensors(raw_history,x,rate,scalar["history_anchor"],scalar["previous_signed"])
    issued=dict(h=scalar["history_anchor"],s=scalar["previous_signed"])
    p=packet(hidden,issued)
    result=replace(p,centre=scalar["forecast"].cuda())
    torch.cuda.synchronize()
    assert scalar["native_denoises"]==4*len(x)
    return result, dict(rate=rate,native_denoises=scalar["native_denoises"],
                        seconds_prepare=perf_counter()-t,frozen_scalar_weights=scalar["weights"])


@torch.inference_mode()
def readout(p, arm, seed):
    begin=perf_counter()
    ckpt=OUT/str(seed)/"deployment"/arm/"step480.pt"
    forecast=field_prediction(p,np.arange(len(p.centre)),arm,ckpt).cpu()
    torch.cuda.synchronize()
    return dict(forecast=forecast,scalar=p.centre.cpu(),arm=arm,seed=seed,field_parameters=20400,
                field_weights=digest(ckpt),seconds_readout=perf_counter()-begin)


def smoke(path):
    rows, raw, stamp=data("development")
    candidates=rows.index[rows.domain.eq("numerical_cylinder") & rows.rate.eq(2)]
    j=int(candidates[0])
    x=raw["x"][j:j+1]
    p,counts=prepare(x,int(rows.iloc[j].rate))
    kind="native_signed"
    new=readout(p,kind,FROZEN)
    cached,_=load_bundle("development",stamp)
    raw={k:raw[k][j:j+1] for k in ("x","rate","signed","motion")}
    fields={k:cached[k][j:j+1] for k in ("h","s")}
    q=frozen_point(raw,fields,ANCHOR/str(FROZEN)/"deployment")
    old=readout(q,kind,FROZEN)
    gap=(new["forecast"]-old["forecast"]).square().mean().sqrt().item()
    gap_scalar=(new["scalar"]-old["scalar"]).square().mean().sqrt().item()
    assert gap<1.2e-4 and gap_scalar<1.2e-4,(gap,gap_scalar)
    assert counts["native_denoises"]==4
    write(path,dict(code=digest(Path(__file__)),stamp=stamp,input_sha256=hash_array(x[0].contiguous()),
                    cached_forecast_rms=gap,cached_scalar_rms=gap_scalar,true_future_used=False,
                    online=counts,readout={k:v for k,v in new.items() if not torch.is_tensor(v)},
                    new_native_denoises=4,new_confirmation_opened=0))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observed",type=Path,nargs="?")
    parser.add_argument("output",type=Path,nargs="?")
    parser.add_argument("--arm",choices=ARMS,default="native_signed")
    parser.add_argument("--seed",choices=SEEDS,type=int,default=FROZEN)
    parser.add_argument("--rate",choices=(1,2),type=int,default=1)
    parser.add_argument("--smoke",type=Path)
    args=parser.parse_args()
    setup()
    if args.smoke:
        smoke(args.smoke)
    else:
        if args.observed is None or args.output is None:
            parser.error("Provide observed and output paths, or use --smoke.")
        x_=torch.load(args.observed,map_location="cpu",weights_only=True)
        p_,rec=prepare(x_,args.rate)
        result=dict(**readout(p_,args.arm,args.seed),**rec)
        with args.output.open("xb") as stream:
            torch.save(result,stream)
