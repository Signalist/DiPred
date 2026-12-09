"""Construct strict source-out-of-fold releases of the actual strongest hidden reference."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from crosslead_hidden import indexed_fields, model_inputs, normalize
from data_band import MatchedWindows
from fit_hidden import FOLDS, ROOT, load, matched_ids, prediction, read_fields, train
from fit_horizon_state import save_receipt
from hidden_cache import HiddenArchive, tensor_keys
from regime_data import HISTORY


HERE=Path(__file__).resolve().parent
OUT=HERE/"nested_hidden"
PREVIOUS=HERE.parent/"matched_generator_support"/"strong_hidden_replay"
CACHE=Path(os.environ.get("DIPRED_MATCHED_GENERATOR_CACHE","/tmp/dipred-matched-generator-support-v1"))
STEPS=960


def frames(p, indices):
    x,y=(p.data[key][indices].cpu() for key in ("x","y"))
    data=torch.cat((x,y),dim=2).transpose(1,2).contiguous().numpy()
    return [{hashlib.sha256(image.tobytes()).hexdigest() for image in case} for case in data]


def exclusion(p, selected, span):
    by_case=frames(p,selected)
    groups=sorted(span.group.unique(),key=lambda x:hashlib.sha256(f"strong-hidden:{x}".encode()).hexdigest())
    assert len(groups)>=4
    for position in (0,1):
        issue=np.flatnonzero(span.group.isin(groups[position::2]).to_numpy())
        seen=set().union(*(by_case[k] for k in issue))
        blocked=span.file.isin(span.file.iloc[issue]).to_numpy()|span.group.isin(span.group.iloc[issue]).to_numpy()
        fit=np.flatnonzero(~blocked & np.array([seen.isdisjoint(x) for x in by_case]))
        assert len(fit)>0 and seen.isdisjoint(set().union(*(by_case[k] for k in fit)))
        yield fit,issue


def ledger(meta,seed):
    rng=np.random.default_rng(seed)
    slots=[z.index.to_numpy() for _,z in meta.groupby("file")]
    return [[int(rng.choice(slots[k])) for k in rng.integers(len(slots),size=4)] for _ in range(STEPS)]


def payload(p, indices, strong):
    history=p.data["refs"][HISTORY][indices].cpu()
    x=p.data["x"][indices].cpu()
    native=p.data["refs"]["native"][indices].cpu()
    table=p.data["rows"].iloc[indices]
    assert x.shape==strong.shape==history.shape==native.shape
    keys=["file","group","boundary","rate"]
    data=table[keys].copy()
    if "origin" in table:
        data["origin"]=table.origin.to_numpy()
    else:
        data["origin"]=table.boundary.to_numpy()
    data["digest"]=tensor_keys(x)
    return dict(rows=data.to_dict("records"),x=x,b=native,h=history,hidden=strong)


def run():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    source=MatchedWindows()
    archive=HiddenArchive()
    release=json.loads((PREVIOUS/"receipt.json").read_text())
    accepted=CACHE/release["cached"]
    assert sha_file(accepted)==release["forecast_only_cache"]
    held_fields=torch.load(accepted,map_location="cpu",weights_only=True)
    logs=[]
    for j,_ in enumerate(FOLDS):
        a,_,panels,pairing,*_=source.fold(j)
        picked=np.asarray(matched_ids(pairing,len(a.data["rows"]))["measured"])
        span=a.data["rows"].iloc[picked].reset_index(drop=True)
        output=torch.zeros_like(a.data["x"][picked],device="cpu")
        nums=np.zeros(len(picked),dtype=int)
        audit=[]
        folder=OUT/str(j)
        for r,(fit,issue) in enumerate(exclusion(a,picked,span)):
            take,off=picked[fit].tolist(),picked[issue].tolist()
            original=read_fields(a,archive,take)
            scale=normalize(indexed_fields(original))
            q=model_inputs(original,scale)["hidden_aligned"]
            v=model_inputs(read_fields(a,archive,off),scale)["hidden_aligned"]
            parent=folder/f"inner{r}"
            parent.mkdir(exist_ok=True,parents=True)
            fixed=a.base()[take].cuda()
            truth=a.data["y"][take].cuda()
            train_order=ledger(span.iloc[fit].reset_index(drop=True),42+j*2+r)
            binding=dict(outer=j,inner=r,fit_hash=tensor_keys(a.data["x"][take]),issue_hash=tensor_keys(a.data["x"][off]),
                         old_architecture=sha_file(ROOT/"crosslead_hidden.py"),old_optimizer=sha_file(ROOT/"fit_hidden.py"),
                         released_public_reference=release["forecast_only_cache"],code=sha_file(__file__))
            label=hashlib.sha256(json.dumps(binding,sort_keys=True).encode()).hexdigest()
            train(parent,"hidden_aligned",q,fixed,truth,train_order,42,label,[],False)
            head=load(parent,STEPS)
            delta,_,_=prediction(head,v,"hidden_aligned")
            assert not delta[:,:,0].any()
            issuance=a.base()[off].cpu()+delta
            output[issue]=issuance
            nums[issue]+=1
            raw_mse=(issuance-a.data["y"][off].cpu()).square().mean((1,3,4))
            audit.append(dict(inner=r,fit_windows=len(take),group_held_windows=len(off),
                              fit_groups=sorted(map(int,span.iloc[fit].group.unique())),
                              held_groups=sorted(map(int,span.iloc[issue].group.unique())),
                              data=label,weight=sha_file(parent/f"step{STEPS}.pt"),
                              full_physical_mse=float(raw_mse.mean())))
        assert (nums==1).all()
        val=next(v for v in panels if v.scope=="measured_original")
        index=held_fields[str(j)]
        assert index["history_sha256"]==tensor_keys(val.data["x"])
        hidden=payload(a,picked.tolist(),output)
        record=payload(val,list(range(len(val.data["x"]))),index["forecast"])
        file=CACHE/f"strict-hidden-outer-{j}-{release['forecast_only_cache'][:12]}.pt"
        targets=CACHE/f"strict-hidden-outer-{j}-{release['forecast_only_cache'][:12]}-targets.pt"
        torch.save(dict(fitting=hidden,held=record),file)
        torch.save(dict(fitting=a.data["y"][picked].cpu(),held=val.data["y"].cpu()),targets)
        save_receipt(folder,"receipt.json",fold=j,inner=audit,source_windows=len(hidden["x"]),held_windows=len(record["x"]),
                     predictors=file.name,predictors_sha256=sha_file(file),label_archive=targets.name,label_sha256=sha_file(targets),
                     no_native_reissue=True,held_release=release["forecast_only_cache"])
        logs.append(dict(fold=j,fitting_cases=len(hidden["x"]),held_cases=len(record["x"]),
                         sources_json=sha_file(folder/"receipt.json"),distinct_fitting_cases=len(set(v["digest"] for v in hidden["rows"]))))
        print("Nested strong anchor fold",j,len(hidden["x"]),len(record["x"]),flush=True)
    pd.DataFrame(logs).to_csv(OUT/"registered.csv",index=False)
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),protocol=sha_file(HERE/"PROTOCOL.md"),
                 issued=release["forecast_only_cache"],models=len(FOLDS)*2,updates=len(FOLDS)*2*STEPS,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
