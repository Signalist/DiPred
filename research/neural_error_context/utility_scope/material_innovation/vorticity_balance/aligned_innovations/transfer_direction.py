"""Decompose measured additive improvement parallel and orthogonal to the frozen motion."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from kinematics_data import digest
from run_innovations import FROZEN, KEYS, read_json, write
from transfer_innovations import ARMS, CACHE, DEST, LOCK, PREVIOUS, PRIOR_CACHE, SEEDS, get


def mean_velocity(a):
    return a.mean((1,3,4))


def main():
    torch.set_num_threads(4)
    issued=read_json(DEST/"issued.json")
    target=read_json(PREVIOUS/"target.json")
    assert issued["freeze"]==digest(LOCK) and issued["old_native_issuance_sha256"]==target["issued_sha256"]
    cached=CACHE/(digest(LOCK)[:20]+"-issued.pt")
    bank=get(cached,issued["cache_sha256"])
    expected=get(PRIOR_CACHE/target["target_path"],target["target_sha256"])
    m=pd.DataFrame(bank["meta"])[list(KEYS)]
    assert all(m[k].tolist()==[r[k] for r in expected["rows"]] for k in ("file","origin","rate","boundary","member"))
    y=expected["y"].double()
    fields=bank["predictions"]
    s=fields["spatial_midpoint"].double()
    records=[]
    for seed in SEEDS:
        v=fields[f"{FROZEN}__{seed}"].double()
        remaining=y-v
        q=v-s
        axes=(1,3,4)
        length=q.square().sum(axes,keepdim=True)
        for arm in ARMS:
            d=fields[f"{arm}__{seed}"].double()-v
            par=((d*q).sum(axes,keepdim=True)/length.clamp_min(1e-20))*q
            perp=d-par
            comp={}
            for label,x in (("parallel",par),("orthogonal",perp),("full",d)):
                comp[label+"_energy"]=mean_velocity(x.square()).numpy()
                comp[label+"_utility"]=mean_velocity(2*x*remaining-x.square()).numpy()
            error=(comp["parallel_utility"]+comp["orthogonal_utility"]-comp["full_utility"])
            assert np.max(abs(error))<1e-11
            for lead in range(20):
                records.append(m.assign(arm=arm,seed=seed,lead=lead+1,
                                        **{k:value[:,lead] for k,value in comp.items()}))
    out=DEST/"direction_leads.csv.gz"
    pd.concat(records,ignore_index=True).to_csv(out,index=False,compression={"method":"gzip","mtime":0})
    write(DEST/"direction_receipt.json",dict(code=digest(Path(__file__)),input_issued=digest(DEST/"issued.json"),
        targets=digest(PREVIOUS/"target.json"),raw=digest(out),file_count=int(m.file.nunique()),
        new_native_denoises=0,independent_confirmation_opened=0))
    print("Verified exact additive utility decomposition",flush=True)


if __name__=="__main__":
    main()
