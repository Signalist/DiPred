"""Distinguish known measured windows from new origins on the same original file."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import torch

from analyze_alignment import paired
from fit_material import banks,set_device
from kinematics_data import digest
from measured_attention import choose
from measured_overlap import HERE,OUT,ROLES
from revision_data import load_roles


def fingerprint(t):
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def main():
    set_device()
    bank,index,_=banks()
    train,meta=choose(bank,index,"fit")
    fit_x,fit_y=(train[k].cpu() for k in ("x","y"))
    reference={(v.file,fingerprint(x),fingerprint(y)) for v,x,y in zip(meta.itertuples(),fit_x,fit_y)}
    assert len(reference)==len(meta)==961
    data,rows,source=load_roles(ROLES,["x","y"])
    lookup=[]
    for row,x,y in zip(rows.itertuples(),data["x"].cpu(),data["y"].cpu()):
        names=(row.file,fingerprint(x),fingerprint(y))
        known=names in reference
        if row.role=="source_selection":
            assert row.file not in set(meta.file)
            group="held_original_file"
        elif known:
            group="exact_training_window"
        else:
            assert row.file in set(meta.file)
            group="new_origin_training_file"
        lookup.append(dict(role=row.role,file=row.file,origin=row.origin,shift=row.shift,group=group,
                           x_sha256=names[1],y_sha256=names[2]))
    tab=pd.DataFrame(lookup)
    tab.to_csv(OUT/"training_start_identity.csv",index=False)
    raw=pd.read_csv(OUT/"ordinary_physical_leads.csv.gz",low_memory=False)
    key=["role","file","origin","shift"]
    data=raw.merge(tab[key+["group"]],on=key,how="inner",validate="many_to_one")
    assert len(data)==len(raw)
    summary=[]
    for mode,g in data.groupby("group"):
        for shift,sub in [(0, g[g["shift"].eq(0)]),(4,g[g["shift"].eq(4)]),(8,g[g["shift"].eq(8)]),("all",g)]:
            if sub.empty:
                continue
            for arm in ("signed_native","signed_parallel","motion_native","mispaired_native","signed_history"):
                comp=sub[sub.arm.isin((arm,"simple_refit"))]
                result=paired(comp,"mse","arm",arm,"simple_refit")
                summary.append(dict(group=mode,shift=shift,arm=arm,original_files=sub.file.nunique(),
                                    issue_windows=sub[key].drop_duplicates().shape[0],**result))
    pd.DataFrame(summary).to_csv(OUT/"training_start_paired.csv",index=False)
    receipt=dict(code=digest(Path(__file__)),source=source,training_true_windows=len(reference),
                 source_issuance_sha=digest(OUT/"receipt.json"),exact_identity_scope="file plus observation and target bytes",
                 native_calls=0, independent_confirmation_opened=0)
    (OUT/"training_start_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(tab.groupby(["group","shift"]).size().to_string())


if __name__=="__main__":
    main()
