"""Complete the held replay from registered raw Native fields without refitting."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fit_anchor import contexts_deploy
from fit_blend import STEPS
from fit_dynamic import setup
from fit_members import load_groups
from fit_phase import GZIP, output_rows, save, trusted
from fit_second_query import scope_second
from fit_substitute import OUT, ARMS, variants
from issue_anchor import data
from kinematics_data import digest
from replay_opened_geometries import verified
from train_scalar import ANCHOR, FROZEN, field_prediction, frozen_point

KEYS=["domain","file","origin","rate","input_sha256","target_sha256"]


def native_book(rows,raw):
    if "native" in raw:
        return raw,"original_issued_cache"
    _,held,_,reg=load_groups(with_shear=True)
    r,v,_,rep=verified()
    held.append((r,dict(x=v["x"],native=v["b"])))
    index, entries=[],[]
    for meta,fields in held:
        key="native" if "native" in fields else "b"
        entries.append(fields[key])
        index.append(meta[KEYS])
    nt=torch.cat(entries,dim=0)
    meta=pd.concat(index,ignore_index=True).reset_index(names="archive_index")
    meta=meta.loc[~meta.duplicated(KEYS,keep="first")]
    exact=rows[KEYS].merge(meta,on=KEYS,validate="one_to_one",how="left",sort=False)
    assert exact.archive_index.notna().all() and len(rows)==len(exact)
    idx=exact.archive_index.to_numpy(dtype=np.int64)
    wave=nt[idx].float().contiguous()
    assert wave.shape==raw["x"].shape and wave.isfinite().all()
    return dict(raw,native=wave),dict(development=reg,replication=rep)


def main():
    r,x,s=data("source")
    _,_,views=contexts_deploy(r,x,s)
    directory=OUT/str(FROZEN)/"deployment"
    parent=ANCHOR/str(FROZEN)/"deployment"
    fits={arm:trusted(directory/arm,"step480.pt") for arm in ARMS}
    for scope,rows,raw,book,indices,links in views:
        signature=data(scope)[2]
        raw,upstream=native_book(rows,raw)
        twin,matched=scope_second(rows,signature,"deployment",scope)
        base=frozen_point(raw,book,parent)
        table=[]
        for arm,p,n in variants(raw,book,base,twin):
            assert n==0
            for stage in STEPS:
                v=field_prediction(p,indices,"native_signed",directory/arm/f"step{stage}.pt")
                output_rows(table,rows.iloc[indices],arm,stage,FROZEN,v.cpu(),raw["y"][indices],base.centre[indices].cpu())
        path=directory/scope
        path.mkdir(exist_ok=True)
        pd.DataFrame(table).to_csv(path/"physical_leads.csv.gz",index=False,compression=GZIP)
        save(path,scope=scope,actual=links,true_history_pair=matched,native_cache=upstream,
             made_with=digest(Path(__file__)),new_native_denoises=0,new_confirmation_opened=0)
        print(scope,len(rows),"Native cache boundaries matched",flush=True)
    save(directory,fold="deployment",definition=digest(directory/"definition.json"),
         updates=sum(v["steps"] for v in fits.values()),new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    setup()
    main()
