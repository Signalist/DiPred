"""Issue a correction after learned history with a single original Native draw."""

import argparse
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from audit_coverage import write
from blend_state_model import StateReader
from episode_data import Support
from fit_anchor import ARMS, OUT as FIT, packet, variants
from fit_coverage import SEED, load_head
from fit_dynamic import setup
from fit_phase import trusted
from fit_training_clock import ORDER, OUT as CLOCK
from history_basis import XOnlyCenter
from infer_blend import apply as first_heads, tensors as signed_inputs
from infer_clock import history_packet
from infer_staged_phase import pack
from issue_anchor import data, load_bundle
from kinematics_data import digest
from prepare_members import hash_array, issue
from revision_data import ReferenceIssue
from blend_data import read_native


@torch.inference_mode()
def readout(raw,book,arm,seed):
    started=perf_counter()
    p,kind=variants(packet(raw,book),arm)
    folder=FIT/str(seed)/"deployment"/arm
    name="step480.pt"
    trusted(folder,name)
    net=StateReader(p.full.shape[1]).cuda().eval()
    net.load_state_dict(torch.load(folder/name,map_location="cpu",weights_only=True))
    idx=torch.arange(len(p.centre),device=p.centre.device)
    forecast=torch.cat([net(p,j,kind)[0].cpu() for j in idx.split(12)])
    torch.cuda.synchronize()
    assert forecast.shape==p.centre.shape and forecast.isfinite().all()
    return dict(forecast=forecast,history_anchor=p.centre.cpu(),seconds_readout=perf_counter()-started,
                weights=digest(folder/name),parameter_count=sum(x.numel() for x in net.parameters()))


@torch.inference_mode()
def infer(x,rate,arm,seed):
    if x.ndim!=5 or x.shape[1:]!=(2,20,32,64) or not len(x) or not x.isfinite().all():
        raise ValueError("Expected finite physical 20-frame observation tensor [N,2,20,32,64].")
    if rate not in (1,2) or arm not in ARMS or seed not in (42,7,109):
        raise ValueError("Choose an available release, rate and seed.")
    x=x.float().contiguous().cpu()
    rows=pd.DataFrame({"rate":[rate]*len(x)})
    torch.cuda.synchronize()
    started=perf_counter()
    aux=Support()
    raw_history=history_packet(x,rows,XOnlyCenter(),aux)
    base=raw_history.anchor.cpu()
    history_inputs=signed_inputs(raw_history,x,rate,base,base)
    h=first_heads(history_inputs,"history_signed",SEED)["forecast"]
    if arm=="observation_only":
        fields=history_inputs
        s=h
        native_denoises=0
    else:
        issued,native_denoises=issue(x,ReferenceIssue(),aux)
        assert native_denoises==4*len(x)
        issued["x"]=x
        p=pack(rows,issued)
        net=load_head(p,CLOCK/str(SEED)/ORDER[2],480)
        n=read_native(p,net)
        fields=signed_inputs(p,x,rate,base,n)
        s=first_heads(fields,"signed",SEED)["forecast"]
    torch.cuda.synchronize()
    elapsed=perf_counter()-started
    q=readout(fields,dict(h=h,s=s),arm,seed)
    return dict(**q,arm=arm,rate=rate,seed=seed,native_denoises=native_denoises,
                seconds_prepare=elapsed,previous_signed=s if native_denoises else None)


def smoke(path):
    if path.exists():
        raise FileExistsError(path)
    r,v,stamp=data("development")
    cached,_=load_bundle("development",stamp)
    j=int(r.index[r.domain.eq("numerical_cylinder") & r.rate.eq(2)][0])
    x=v["x"][j:j+1]
    rate=int(r.iloc[j].rate)
    p=infer(x,rate,"native_free",42)
    h=infer(x,rate,"observation_only",42)
    predicted=readout({k:v[k][j:j+1] for k in ("x","signed","motion","rate")},
                    {k:cached[k][j:j+1] for k in ("h","s")},"native_free",42)
    error=(p["forecast"]-predicted["forecast"]).square().mean().sqrt().item()
    assert error<1.2e-4,(error,r.iloc[j].input_sha256)
    assert p["native_denoises"]==4 and h["native_denoises"]==0
    write(path,dict(code=digest(Path(__file__)),input_sha256=hash_array(x[0].contiguous()),
                    prior_development_stamp=stamp,live_cache_rms=error,true_future_used=False,
                    new_native_denoises=4,new_confirmation_opened=0,
                    configurations={q["arm"]:{k:a for k,a in q.items() if not torch.is_tensor(a)} for q in (p,h)}))


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("observed",type=Path,nargs="?")
    a.add_argument("output",type=Path,nargs="?")
    a.add_argument("--arm",choices=ARMS,default="native_free")
    a.add_argument("--seed",choices=(42,7,109),type=int,default=42)
    a.add_argument("--rate",choices=(1,2),type=int,default=1)
    a.add_argument("--smoke",type=Path)
    opt=a.parse_args()
    setup()
    if opt.smoke:
        smoke(opt.smoke)
    else:
        if opt.observed is None or opt.output is None:
            a.error("Provide observed and output paths, or use --smoke.")
        data_=torch.load(opt.observed,map_location="cpu",weights_only=True)
        result=infer(data_,opt.rate,opt.arm,opt.seed)
        with opt.output.open("xb") as stream:
            torch.save(result,stream)
