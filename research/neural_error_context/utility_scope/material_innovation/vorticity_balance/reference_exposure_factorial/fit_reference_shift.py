"""Describe the signed training-target change between the two frozen references."""

from pathlib import Path

import pandas as pd
import torch

from cf_archive import read_cache
from fit_material import set_device
from kinematics_data import digest
from motion_controls import SEEDS
from run_factorial import HERE
from run_innovations import KEYS,frozen_point,write


def moments(field):
    return field.mean((1,3,4)).cpu().numpy()


@torch.no_grad()
def main():
    set_device()
    torch.set_num_threads(4)
    panel,bank,index,cache=next(iter(read_cache()))
    assert panel=="fit" and index.file.nunique()==28
    m=index[list(KEYS)]
    values=[]
    for seed in SEEDS:
        oof=frozen_point(bank,index,cache,seed,True).double()
        full=frozen_point(bank,index,cache,seed,False).double()
        y=bank["y"].double()
        shift=full-oof
        start=y-oof
        finish=y-full
        columns=dict(oof_mse=moments(start.square()),full_mse=moments(finish.square()),
                     shift_energy=moments(shift.square()),signed_alignment=moments(2*start*shift))
        for lead in range(20):
            values.append(m.assign(seed=seed,lead=lead+1,**{k:v[:,lead] for k,v in columns.items()}))
    raw=pd.concat(values,ignore_index=True)
    err=(raw.oof_mse-raw.full_mse)-(raw.signed_alignment-raw.shift_energy)
    assert err.abs().max()<1e-12
    out=HERE/"fit_shift.csv.gz"
    raw.to_csv(out,index=False,compression={"method":"gzip","mtime":0})
    write(HERE/"fit_shift_receipt.json",dict(code=digest(Path(__file__)),physical_identity_max_error=float(err.abs().max()),
         fit_files=28,seeds=list(SEEDS),records=len(raw),raw=digest(out),independent_confirmation_opened=0,
         new_native_denoises=0))
    print("Verified fit reference-shift energy identity on",len(raw),"frame records",flush=True)


if __name__=="__main__":
    main()
