"""Reissue measured hidden references using leave-one-operating-group-out source fits."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from crosslead_hidden import indexed_fields, model_inputs, normalize
from data_band import MatchedWindows
from fit_hidden import FOLDS, load, matched_ids, prediction, read_fields, train
from fit_horizon_state import save_receipt
from hidden_cache import HiddenArchive, tensor_keys
from prepare_nested_hidden import CACHE, OUT as HALF, STEPS, frames, ledger


HERE=Path(__file__).resolve().parent
OUT=HERE/"source_issues"


def run():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    dataset=MatchedWindows()
    captured=HiddenArchive()
    contents=[]
    half_hash=sha_file(HALF/"receipt.json")
    for j,_ in enumerate(FOLDS):
        p,_,_,mapping,*_=dataset.fold(j)
        ids=np.asarray(matched_ids(mapping,len(p.data["rows"]))["measured"])
        m=p.data["rows"].iloc[ids].reset_index(drop=True)
        hashed=frames(p,ids)
        record=json.loads((HALF/str(j)/"receipt.json").read_text())
        f=CACHE/record["predictors"]
        label=CACHE/record["label_archive"]
        assert sha_file(f)==record["predictors_sha256"] and sha_file(label)==record["label_sha256"]
        q=torch.load(f,map_location="cpu",weights_only=True)
        assert tensor_keys(p.data["x"][ids])==[v["digest"] for v in q["fitting"]["rows"]]
        target=torch.load(label,map_location="cpu",weights_only=True)["fitting"]
        strong=torch.zeros_like(target)
        covered=np.zeros(len(ids),dtype=int)
        folder=OUT/str(j)
        restrictions=[]
        for k in sorted(m.group.unique()):
            inner=np.flatnonzero(m.group.eq(k).to_numpy())
            retained=set().union(*(hashed[z] for z in inner))
            blocked=m.group.eq(k)|m.file.isin(m.file.iloc[inner])
            good=np.flatnonzero(~blocked.to_numpy() & np.array([retained.isdisjoint(z) for z in hashed]))
            assert len(good)>len(ids)//2
            i=ids[good].tolist()
            h=ids[inner].tolist()
            a=read_fields(p,captured,i)
            scale=normalize(indexed_fields(a))
            legal=model_inputs(a,scale)["hidden_aligned"]
            held=model_inputs(read_fields(p,captured,h),scale)["hidden_aligned"]
            owned=folder/str(k)
            owned.mkdir(parents=True,exist_ok=True)
            order=ledger(m.iloc[good].reset_index(drop=True),42+j)
            proof=hashlib.sha256(json.dumps([half_hash,sha_file(__file__),j,int(k),i,h]).encode()).hexdigest()
            train(owned,"hidden_aligned",legal,p.base()[i].cuda(),p.data["y"][i].cuda(),
                  order,42,proof,[],False)
            head=load(owned,STEPS)
            delta,_,_=prediction(head,held,"hidden_aligned")
            assert not delta[:,:,0].any()
            strong[inner]=p.base()[h].cpu()+delta
            covered[inner]+=1
            restrictions.append(dict(held_group=int(k),fitting_size=len(i),issued_size=len(h),
                                     fit_groups=sorted(map(int,m.iloc[good].group.unique())),
                                     weight=sha_file(owned/f"step{STEPS}.pt")))
            print("Near-full source issue",j,int(k),len(i),len(h),flush=True)
        assert (covered==1).all()
        loc=CACHE/f"near-full-hidden-source-{j}-{half_hash[:12]}.pt"
        torch.save(strong,loc)
        risks=m[["file","group","rate","boundary"]].assign(
            half=(q["fitting"]["hidden"]-target).square().mean((1,2,3,4)).numpy(),
            near_full=(strong-target).square().mean((1,2,3,4)).numpy(),fold=j)
        risks.to_csv(folder/"source_risks.csv",index=False)
        save_receipt(folder,"receipt.json",half_ref=sha_file(HALF/str(j)/"receipt.json"),new_reference=loc.name,
                     new_reference_sha256=sha_file(loc),train_partitions=restrictions,windows=len(ids),no_training_target_in_new_issue=True,
                     updates=len(restrictions)*STEPS,fold=j)
        contents.append(risks)
    table=pd.concat(contents,ignore_index=True)
    table.to_csv(OUT/"source_risks.csv",index=False)
    per_file=table.groupby(["fold","file"])[["half","near_full"]].mean().groupby(level="fold").mean()
    per_file.to_csv(OUT/"summary.csv")
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),protocol=sha_file(HERE/"PROTOCOL.md"),half=half_hash,
                 fold_count=len(FOLDS),new_native_denoises=0,new_confirmation_opened=0)
    print(per_file.to_string(),flush=True)


if __name__=="__main__":
    run()
