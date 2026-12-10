"""Bind strong Native/strict-history fields and causal short forecasts on the source archive."""

import argparse
from pathlib import Path
import os

import numpy as np
import pandas as pd
import torch

from cf_archive import HERE as CALIBRATION,read_cache
from cylinder_data import BASE,HISTORY
from episode_data import Support
from fit_confidence import clock_apply
from fit_cylinder_state import predict,restore,verify_clock
from fit_material import set_device
from history_basis import native_defaults
from innovation_fields import InnovationReadout
from kinematics_data import digest
from motion_controls import SEEDS
from motion_query import RESULTS as QUERY,legal_bank
from run_factorial import OUT as FACTORIAL, WEIGHTS,no_native
from run_innovations import RUNS as ALIGNED, InputBank, frozen_point, infer, read_json, write

HERE=Path(__file__).resolve().parent
CACHE=Path(os.environ.get("DIPRED_RELATIVE_HINDCAST_CACHE","/tmp/dipred-relative-hindcast-v1"))
CUTS=(8,12,16)
REFS=("native","simple_refit","prior_final","empirical","fforma6","ordinary_logit",
      "strong_state_history",BASE,HISTORY)
POINT_WEIGHTS=("A","H")


def checkpoint(root, detail):
    arm=root/"history"
    proof=read_json(arm/"receipt.json")
    name="step600.pt"
    assert digest(arm/name)==proof["products"][name] and digest(arm/"receipt.json")==detail
    m=InnovationReadout().cuda().eval()
    m.load_state_dict(torch.load(arm/name,map_location="cpu",weights_only=True))
    return m


class Anchors:
    def __init__(self,seed):
        self.seed=seed
        full=ALIGNED/f"in_fit_{seed}"
        base=FACTORIAL/str(seed)
        p=read_json(full/"receipt.json")
        t=read_json(base/"receipt.json")
        self.native=checkpoint(full,p["arms"]["history"])
        self.strict=checkpoint(base/"strict_history",t["arms"]["strict_history"]["history"])
        self.clock=read_json(base/"lock.json")["strict_clock"]
        s=read_json(WEIGHTS)["models"]["motion_zero_native"][str(seed)]
        self.history_state=restore("history_only",600,QUERY/"motion_zero_native"/str(seed),
                                   {"heads":{"history_only":s}})
        self.identity=dict(native_head=digest(full/"receipt.json"),strict_head=digest(base/"receipt.json"))

    def issue(self,bank,index,cache):
        f=frozen_point(bank,index,cache,self.seed,False)
        strict=no_native(bank)
        raw = predict(self.history_state,legal_bank(strict,index,"motion_zero_native"),index,"history_only")
        h = bank[HISTORY]
        v,_=clock_apply({int(k):v for k,v in self.clock.items()},index,h,raw-h)
        cond = {k:bank[k] for k in ("x","native","history_endpoint",HISTORY)}
        a = infer(self.native,InputBank(cond,f,index),"history")
        b = infer(self.strict,InputBank(dict(cond,native=h),v,index),"history")
        return dict(A=a.cpu(),H=b.cpu())


@torch.no_grad()
def short_forecasts(x, helper):
    saved=[]
    for cut in CUTS:
        prefix=x[:,:,:cut].contiguous()
        before=x[:,:,:cut].clone()
        f,aux=helper.forecasts(prefix)
        r,l=aux.unbind(2)
        forward=torch.stack((f,r,l),dim=1)
        assert torch.equal(before,prefix) and forward.shape==(len(x),3,2,4,32,64)
        saved.append(forward)
    return torch.stack(saved,dim=1).cpu()


@torch.no_grad()
def aux_full(x,helper):
    last=x[:,:,-1:]
    step=(last-x[:,:,-5:-4])/4
    t=torch.arange(1,21,device=x.device,dtype=x.dtype)[None,None,:,None,None]
    p=helper.ff(x)[:,:,:20]
    r=helper.transition(x,20)
    linear=last+t*step
    z=torch.stack((p,r,linear),dim=1)
    assert z.shape==(len(x),3,2,20,32,64) and z.isfinite().all()
    return z.cpu()


def match_existing(panel,index,bank,pred,seed):
    if panel=="fit":
        return None
    proof=FACTORIAL.parent/"results/files.csv"
    c=pd.read_csv(proof,usecols=["panel","rate","file","arm","cell","seed","checkpoint","mse"])
    r=index[["rate","file"]].copy()
    y=bank["y"].cpu()
    errors={}
    for method,cell in (("A","full_target_full_features"),("H","strict_history")):
        d=c[c.panel.eq(panel)&c.seed.eq(seed)&c.checkpoint.eq(600)&c.cell.eq(cell)&c.arm.eq("history")]
        actual=r.assign(score=(pred[method]-y).square().mean((1,2,3,4)).numpy()).groupby(["rate","file"]).score.mean()
        before=d.set_index(["rate","file"]).mse
        assert len(actual)==len(before)
        gap=(actual-before).abs().max()
        assert gap<1e-7,gap
        errors[method]=float(gap)
    return errors


def save(data,path):
    temp=path.with_suffix(f".{os.getpid()}.part")
    torch.save(data,temp)
    temp.replace(path)
    return digest(path)


def build():
    set_device()
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=True
    native_defaults()
    CACHE.mkdir(exist_ok=True,parents=True)
    support=Support()
    engines={seed:Anchors(seed) for seed in SEEDS}
    manifest={}
    for panel,bank,index,cache in read_cache():
        verify_clock(index,bank)
        x=bank["x"]
        past=torch.cat([short_forecasts(t.contiguous(),support) for t in x.split(12)])
        issued=torch.cat([aux_full(t.contiguous(),support) for t in x.split(12)])
        a={seed:m.issue(bank,index,cache) for seed,m in engines.items()}
        checks={str(seed):match_existing(panel,index,bank,pred,seed) for seed,pred in a.items()}
        meta=index.to_dict("records")
        observed=dict(x=x.cpu(),past_issues=past,auxiliary=issued,anchors=a,
                      references={k:bank[k].cpu() for k in REFS},rows=meta)
        st=save(observed,CACHE/f"{panel}-observed.pt")
        ty=save(dict(y=bank["y"].cpu(),rows=meta),CACHE/f"{panel}-target.pt")
        manifest[panel]=dict(observed=st,target=ty,rows=len(meta),files=int(index.file.nunique()),
                             archived_anchor_mse_max_difference=checks)
        print("Bound",len(meta),"windows",panel,"and matched both archived anchors",flush=True)
    write(HERE/"archive.json",dict(code=digest(Path(__file__)),protocol=digest(HERE/"PROTOCOL.md"),
          upstream=digest(CALIBRATION/"archive_receipt.json"),upstream_weights={str(s):e.identity for s,e in engines.items()},
          auxiliary_implementation=digest(Path(__import__("inspect").getfile(Support))),
          support_cuts=list(CUTS),support_window=4,panels=manifest,independent_confirmation_opened=0,new_native_denoises=0))


def load(panel, past_only=False):
    receipt=read_json(HERE/"archive.json")
    p=receipt["panels"][panel]
    root=CACHE/f"{panel}-observed.pt"
    assert digest(root)==p["observed"]
    record=torch.load(root,map_location="cpu",weights_only=False)
    index=pd.DataFrame(record["rows"])
    assert index.file.nunique()==p["files"] and len(index)==p["rows"]
    if past_only:
        return record,index
    target=CACHE/f"{panel}-target.pt"
    assert digest(target)==p["target"]
    scored=torch.load(target,map_location="cpu",weights_only=False)
    assert record["rows"]==scored["rows"]
    return record,index,scored["y"]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.parse_args()
    build()
