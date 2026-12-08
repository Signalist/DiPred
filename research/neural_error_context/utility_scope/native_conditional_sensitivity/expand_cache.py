"""Reuse the registered screen responses and issue each remaining window once."""

from native_jvp import RESPONSES, STEPS, native_loader, response

import argparse
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cache_sensitivity import HERE, roster
from context_data import CASE
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from kinematics_data import digest


def run(batch):
    out,screen = HERE/"full",HERE/"screen"
    out.mkdir(exist_ok=True)
    if (out/"receipt.json").is_file() and (out/"response.pt").is_file():
        trusted(out,"response.pt")
        return
    inc = trusted(screen,"response.pt")
    old = pd.read_csv(screen/"inputs.csv.gz").set_index("input_sha256",drop=False)
    old_timing = pd.read_csv(screen/"issue.csv.gz").set_index("input_sha256",drop=False)
    assert old.index.is_unique and old.index.tolist()==old_timing.index.tolist()
    old["cache_index"] = np.arange(len(old))
    cached = torch.load(screen/"response.pt",map_location="cpu",weights_only=True)
    groups,fixed,identity = roster("full")
    declared = pd.concat([g[CASE] for g,v in groups],ignore_index=True)
    assert declared.input_sha256.is_unique and set(old.index)<=set(declared.input_sha256)
    declared.to_csv(out/"inputs.csv.gz",index=False,compression=GZIP)
    bank = {k:torch.empty((len(declared),*v.shape[1:]),dtype=v.dtype) for k,v in cached.items()}
    native = native_loader()
    wd = Path(type(native).__init__.__globals__["CHECKPOINT"])
    sch = Path(inspect.getfile(type(native.net)))
    assert inc["native_checkpoint"]==digest(wd) and inc["scheduler"]==digest(sch)
    assert inc["code"]["native_jvp.py"]==digest(HERE/"native_jvp.py")
    used,logs,offset = 0,[],0
    for rows,fields in groups:
        available = rows.input_sha256.isin(old.index)
        present = np.flatnonzero(available)
        hold = rows.iloc[present][CASE]
        detail = old.loc[hold.input_sha256]
        assert hold.target_sha256.tolist()==detail.target_sha256.tolist()
        for name in RESPONSES:
            bank[name][offset+present] = cached[name][detail.cache_index.to_numpy()]
        logs.append(old_timing.loc[hold.input_sha256].reset_index(drop=True).assign(reused=True))
        need = np.flatnonzero(~available)
        for ids in np.array_split(need,max(1,(len(need)+batch-1)//batch)):
            if not len(ids):
                continue
            legal = (fields[name][ids] for name in ("x","error","native"))
            arms,log = response(native,*legal)
            used += log["calls"]
            for name in RESPONSES:
                bank[name][offset+ids] = arms[name]
            logs.append(rows.iloc[ids][CASE].assign(cached_rms=log.pop("cached_rms"),
                       adjoint_error=log.pop("adjoint_error"),actual_steps_per_window=4,reused=False,**log))
        offset += len(rows)
        print(f"{len(rows)} registered rows, {len(need)} new and {len(present)} reused",flush=True)
    raw = pd.concat(logs,ignore_index=True).set_index("input_sha256",drop=False).loc[declared.input_sha256]
    assert raw.index.is_unique and used==int((~raw.reused).sum())*4
    raw.to_csv(out/"issue.csv.gz",index=False,compression=GZIP)
    torch.save(bank,out/"response.pt")
    save(out,profile="full",data=identity,anchor=fixed["anchor"],source_anchors=fixed["fixed_risk"],
         code={n:digest(HERE/n) for n in ("PROTOCOL.md","native_jvp.py","expand_cache.py")},
         scheduler=digest(sch),native_checkpoint=digest(wd),screen_cache=digest(screen/"receipt.json"),
         actual_inputs=len(raw),phases=list(STEPS),new_native_denoises=used,reused_inputs=int(raw.reused.sum()),
         new_confirmation_opened=0,no_target_in_cache=True,device=torch.cuda.get_device_name())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch",type=int,default=4)
    opt = p.parse_args()
    if opt.batch<1:
        p.error("--batch must be positive")
    setup()
    run(opt.batch)
