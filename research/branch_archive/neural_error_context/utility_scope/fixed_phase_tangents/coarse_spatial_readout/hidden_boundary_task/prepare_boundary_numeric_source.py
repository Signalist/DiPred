"""Export admitted numeric source direct fields and disjoint measured/numerical identities."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from data_band import MatchedWindows
from fit_hidden import FOLDS, matched_ids
from fit_horizon_state import save_receipt
from hidden_cache import tensor_keys
from prepare_nested_hidden import CACHE
from regime_data import HISTORY


HERE=Path(__file__).resolve().parent
OUT=HERE/"numerical_source"


def signatures(x,y):
    bank=torch.cat((x,y),dim=2).transpose(1,2).contiguous().cpu().numpy()
    return {hashlib.sha256(v.tobytes()).digest() for w in bank for v in w}


def run():
    torch.set_num_threads(4)
    dataset=MatchedWindows()
    records=[]
    for j,_ in enumerate(FOLDS):
        a,b,open_panels,matches,*_=dataset.fold(j)
        offset=len(a.data["rows"])
        ids=[q-offset for q in matched_ids(matches,offset)["numerical"]]
        raw=b.data
        x,y,native,h=(
            raw["x"][ids].cpu(),raw["y"][ids].cpu(),raw["refs"]["native"][ids].cpu(),raw["refs"][HISTORY][ids].cpu())
        signature=signatures(x,y)
        meta=raw["rows"].iloc[ids].copy()
        columns=["file","boundary","group","rate"]
        meta=meta[columns].assign(origin=(raw["rows"].iloc[ids].origin.to_numpy() if "origin" in raw["rows"] else meta.boundary.to_numpy()))
        for col in ("boundary","group","rate","origin"):
            a0=pd.to_numeric(meta[col])
            assert a0.eq(a0.astype(np.int64)).all(), (col,a0)
            meta[col]=a0.astype(np.int64)
        meta["file"]=meta.file.astype(str)
        for held in open_panels:
            actual=held.data
            assert set(meta.group).isdisjoint(actual["rows"].group)
            assert set(meta.file).isdisjoint(actual["rows"].file)
            assert signature.isdisjoint(signatures(actual["x"],actual["y"]))
        output=CACHE/f"boundary-numerical-source-{j}.pt"
        targets=CACHE/f"boundary-numerical-source-target-{j}.pt"
        torch.save(dict(x=x,b=native,h=h,hidden=b.direct[ids].cpu(),rows=meta.to_dict("records"),identity=tensor_keys(x)),output)
        torch.save(y,targets)
        records.append(dict(fold=j,windows=len(ids),originals=meta.file.nunique(),file=output.name,data=sha_file(output),
                            targets=targets.name,label_sha256=sha_file(targets),source_groups=sorted(map(int,meta.group.unique()))))
        print("Legal numerical training sources",j,len(ids),flush=True)
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(records).to_csv(OUT/"files.csv",index=False)
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),protocol=sha_file(HERE/"NUMERICAL_REFIT_PROTOCOL.md"),
                 data_provenance=dataset.provenance,no_complete_frame_overlap=0,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
