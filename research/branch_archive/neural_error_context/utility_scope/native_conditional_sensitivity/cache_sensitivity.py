"""Cache label-free conditional responses and their registered input identities."""

from native_jvp import RESPONSES, STEPS, native_loader, response

import argparse
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from capture_features import selection
from context_data import CASE, load_groups, subset
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from kinematics_data import digest

HERE = Path(__file__).resolve().parent


def roster(profile):
    (src,fields),held,settings,identities = load_groups(with_shear=profile!="smoke")
    if profile=="screen":
        fit = subset(src,fields,selection(src,True))
        first = subset(*held[0],selection(held[0][0],False))
        groups = [fit,first,held[1]]
    elif profile=="smoke":
        rows,v = held[0]
        ids = [np.flatnonzero(rows.domain.eq(name) & rows.panel.eq("activity"))[0]
               for name in ("rayleigh_benard","source")]
        groups = [subset(rows,v,ids)]
    else:
        groups = [(src,fields),*held]
    return groups,settings,identities


def run(profile,batch):
    out = HERE/profile
    out.mkdir(exist_ok=True)
    if (out/"receipt.json").is_file() and (out/"response.pt").is_file():
        trusted(out,"response.pt")
        return
    groups,fixed,identity = roster(profile)
    registrations = pd.concat([m[CASE] for m,v in groups],ignore_index=True)
    assert not registrations.input_sha256.duplicated().any()
    registrations.to_csv(out/"inputs.csv.gz",index=False,compression=GZIP)
    native = native_loader()
    bank = {k:[] for k in RESPONSES}
    logs = []
    for rows,pack in groups:
        legal = {k:pack[k] for k in ("x","error","native")}
        for i in np.array_split(np.arange(len(rows)),max(1,(len(rows)+batch-1)//batch)):
            val,a = response(native,*(legal[k][i] for k in ("x","error","native")),check=profile=="smoke")
            for k,value in val.items():
                bank[k].append(value)
            logs.append(rows.iloc[i][CASE].assign(cached_rms=a.pop("cached_rms"),
                        adjoint_error=a.pop("adjoint_error"),actual_steps_per_window=4,**a))
        print(f"{len(rows)} registered windows, four primal native calls per window",flush=True)
    raw = pd.concat(logs,ignore_index=True)
    assert raw.input_sha256.tolist()==registrations.input_sha256.tolist()
    raw.to_csv(out/"issue.csv.gz",index=False,compression=GZIP)
    torch.save({k:torch.cat(q) for k,q in bank.items()},out/"response.pt")
    wd = type(native).__init__.__globals__["CHECKPOINT"]
    save(out,profile=profile,data=identity,anchor=fixed["anchor"],source_anchors=fixed["fixed_risk"],
         code={n:digest(HERE/n) for n in ("PROTOCOL.md","native_jvp.py","cache_sensitivity.py")},
         scheduler=digest(Path(inspect.getfile(type(native.net)))),native_checkpoint=digest(Path(wd)),
         actual_inputs=len(raw),phases=list(STEPS),new_native_denoises=4*len(raw),new_confirmation_opened=0,
         no_target_in_cache=True,device=torch.cuda.get_device_name())


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile",choices=("smoke","screen","full"),default="screen")
    parser.add_argument("--batch",type=int,default=4)
    args = parser.parse_args()
    if args.batch<1:
        parser.error("batch must be positive")
    setup()
    run(args.profile,args.batch)
